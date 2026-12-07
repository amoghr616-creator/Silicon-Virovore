#!/usr/bin/env python3
"""Export the four chart panels (Figures 4-7) from the AmphiMize poster PDF.

The original chart data are not embedded as a complete editable table in the PDF.
For an exact visual match, this script renders page 1 and crops the original chart
panels. Fonts, font sizes, labels, colors, gridlines, annotations, borders, and
relative spacing therefore come from the poster itself rather than an approximate
Matplotlib redraw.

Usage:
    python3 poster_chart_export.py \
        --pdf "Ramesh, Amogh Poster 2026-2.pdf" \
        --outdir poster_graphs_png \
        --dpi 400

Dependencies:
    python3 -m pip install pypdfium2 pillow
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageDraw

try:
    import pypdfium2 as pdfium
except ImportError as exc:  # pragma: no cover - exercised on user machine
    raise SystemExit(
        "Missing dependency pypdfium2. Install with:\n"
        "  python3 -m pip install pypdfium2 pillow"
    ) from exc

BASE_DPI = 250
PAGE_INDEX = 0  # first page; zero based

# Crop coordinates are measured on a 250-DPI render of page 1.
# Each rectangle includes the light-cyan chart-card frame from the poster.
# Coordinates are [left, top, right, bottom), in rendered pixels.
CHARTS: dict[str, dict[str, Any]] = {
    "Fig4_Prototype1_Median_Top5_DeltaG": {
        "caption": "Figure 4 - Prototype 1: Median Top-5 Delta G",
        "bbox_250dpi": [1942, 2512, 3113, 3254],
    },
    "Fig5_Prototype2_Adaptive_Baseline_Fitness": {
        "caption": "Figure 5 - Prototype 2: Adaptive and Baseline Best Fitness",
        "bbox_250dpi": [3102, 2512, 4225, 3254],
    },
    "Fig6_Prototype3_PPIKB_Correlation_CI": {
        "caption": "Figure 6 - Prototype 3: PPIKB Score vs Measured pKd",
        "bbox_250dpi": [1942, 3234, 3113, 3930],
    },
    "Fig7_P1_P4_Matched_Native_Fitness": {
        "caption": "Figure 7 - P1-P4 Matched Comparisons: Mean Paired Change in Native Fitness",
        "bbox_250dpi": [1942, 3936, 3763, 4942],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scaled_bbox(bbox: list[int], scale: float, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    out = (
        round(left * scale),
        round(top * scale),
        round(right * scale),
        round(bottom * scale),
    )
    width, height = image_size
    l, t, r, b = out
    if l < 0 or t < 0 or r > width or b > height or l >= r or t >= b:
        raise ValueError(f"Crop {out} is outside rendered page size {image_size}")
    return out


def make_contact_sheet(images: list[tuple[str, Image.Image]], out_path: Path) -> None:
    """Create a labelled overview PNG; individual images remain full resolution."""
    thumb_w = 1000
    gap = 36
    pad = 36
    label_h = 58
    thumbs: list[tuple[str, Image.Image]] = []
    for name, image in images:
        ratio = thumb_w / image.width
        thumb = image.resize((thumb_w, round(image.height * ratio)), Image.Resampling.LANCZOS)
        thumbs.append((name, thumb))

    row_heights = [max(im.height + label_h for _, im in thumbs[:2]),
                   max(im.height + label_h for _, im in thumbs[2:])]
    canvas_w = pad * 2 + thumb_w * 2 + gap
    canvas_h = pad * 2 + sum(row_heights) + gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#EAF7FC")
    draw = ImageDraw.Draw(canvas)
    positions = [
        (pad, pad),
        (pad + thumb_w + gap, pad),
        (pad, pad + row_heights[0] + gap),
        (pad + thumb_w + gap, pad + row_heights[0] + gap),
    ]
    for (name, thumb), (x, y) in zip(thumbs, positions):
        draw.text((x, y), name.replace("_", " "), fill="#082F4F", stroke_width=0)
        canvas.paste(thumb, (x, y + label_h))
    canvas.save(out_path, format="PNG", optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export exact PNG crops of Figures 4-7 from the poster PDF."
    )
    parser.add_argument(
        "--pdf", required=True,
        help="Path to the original poster PDF (e.g. Ramesh, Amogh Poster 2026-2.pdf).",
    )
    parser.add_argument(
        "--outdir", default="poster_graphs_png",
        help="Output directory (default: poster_graphs_png).",
    )
    parser.add_argument(
        "--dpi", type=int, default=400,
        help="Render resolution; 400 DPI is recommended for Google Sheets (default: 400).",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()

    if not pdf_path.is_file():
        print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
        return 2
    if args.dpi < 150 or args.dpi > 1200:
        print("ERROR: choose a DPI between 150 and 1200.", file=sys.stderr)
        return 2

    outdir.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(str(pdf_path))
    if len(pdf) <= PAGE_INDEX:
        print("ERROR: source PDF has no page 1.", file=sys.stderr)
        return 2

    page = pdf[PAGE_INDEX]
    scale = args.dpi / 72.0
    bitmap = page.render(scale=scale)
    rendered = bitmap.to_pil().convert("RGB")

    # Expected poster page is 1728 x 1440 PDF points. Warn, rather than silently
    # changing the crop geometry, if a different source PDF is supplied.
    expected_w = round(1728 * args.dpi / 72)
    expected_h = round(1440 * args.dpi / 72)
    if abs(rendered.width - expected_w) > 2 or abs(rendered.height - expected_h) > 2:
        print(
            f"WARNING: rendered page is {rendered.size}; expected about "
            f"({expected_w}, {expected_h}). Verify this is the same poster revision."
        )

    # Crop coordinates are tied to 250 DPI, independently of requested DPI.
    ratio = args.dpi / BASE_DPI
    outputs: list[dict[str, Any]] = []
    contact_images: list[tuple[str, Image.Image]] = []

    for name, spec in CHARTS.items():
        crop_box = scaled_bbox(spec["bbox_250dpi"], ratio, rendered.size)
        crop = rendered.crop(crop_box)
        output_path = outdir / f"{name}.png"
        crop.save(output_path, format="PNG", dpi=(args.dpi, args.dpi), optimize=True)
        contact_images.append((name, crop.copy()))
        outputs.append({
            "file": output_path.name,
            "caption": spec["caption"],
            "crop_pixels_at_250dpi": spec["bbox_250dpi"],
            "crop_pixels_at_requested_dpi": list(crop_box),
            "image_size_px": list(crop.size),
            "dpi": args.dpi,
            "sha256": sha256_file(output_path),
        })
        print(f"[OK] {output_path}  {crop.width}x{crop.height}px")

    contact_path = outdir / "Poster_Graphs_Contact_Sheet.png"
    make_contact_sheet(contact_images, contact_path)
    print(f"[OK] {contact_path}")

    manifest = {
        "source_pdf": str(pdf_path),
        "source_pdf_sha256": sha256_file(pdf_path),
        "source_page": 1,
        "render_dpi": args.dpi,
        "method": "Render original PDF page and crop original chart panels; no redraw or data alteration.",
        "style_preservation": [
            "Original embedded PDF fonts and sizes",
            "Original text, labels, annotations, gridlines, tick marks and point/bar styling",
            "Original chart backgrounds and light-cyan panel borders",
        ],
        "outputs": outputs,
        "note": (
            "These PNGs are exact visual exports, not editable chart objects. "
            "The PDF does not provide the full underlying chart data needed to rebuild every plotted point exactly."
        ),
    }
    manifest_path = outdir / "Poster_Graphs_Export_Manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] {manifest_path}")
    print("Done. Insert the individual PNG files into Google Sheets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
