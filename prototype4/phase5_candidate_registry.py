#!/usr/bin/env python3
"""Append-only registry for frozen computational predictions and independent measurements.

This is an offline record-keeping tool. It does not run experiments, infer activity,
or modify candidate-generation behavior.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "prototype4/results/phase5/candidate_validation"
PREDICTION_FIELDS = [
    "prediction_record_id", "candidate_id", "sequence", "sequence_sha256", "sequence_length",
    "model_version", "prediction_run_id", "prediction_timestamp_utc", "registry_ingest_timestamp_utc",
    "target_structure_id", "target_structure_sha256", "target_chain", "target_site",
    "prediction_score_name", "prediction_score", "prediction_score_units", "score_direction",
    "estimated_error", "estimated_error_units", "uncertainty_method",
    "applicability_status", "target_evidence_status", "source_file", "source_file_sha256",
    "source_row_number", "source_row_json", "record_sha256"
]
MEASUREMENT_FIELDS = [
    "measurement_id", "candidate_id", "independent_experiment_id", "assay_name",
    "endpoint_name", "measured_activity_value", "measured_activity_units", "replicate_id",
    "measurement_timestamp_utc", "measurement_source_reference", "blinded_to_prediction",
    "quality_control_status", "success_criteria_id", "notes", "measurement_record_sha256"
]

def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def _sha_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z")

def _csv_init(path: Path, fields: list[str]) -> None:
    if path.exists():
        with path.open(newline="",encoding="utf-8") as f:
            header=next(csv.reader(f),[])
        if header != fields:
            raise RuntimeError(f"Registry schema mismatch at {path}; refusing to rewrite existing file")
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        csv.DictWriter(f,fieldnames=fields).writeheader()

def initialize_registry(directory: Path = DEFAULT_DIR) -> dict:
    directory=Path(directory)
    _csv_init(directory/"candidate_predictions.csv",PREDICTION_FIELDS)
    _csv_init(directory/"experimental_measurements.csv",MEASUREMENT_FIELDS)
    manifest_path=directory/"registry_manifest.json"
    manifest={
        "schema_version":1,
        "created_or_initialized_utc":_utc_now(),
        "prediction_file":"candidate_predictions.csv",
        "measurement_file":"experimental_measurements.csv",
        "policy":"Append-only prediction snapshots; experimental measurements are separate records; prediction fields are never overwritten.",
        "activity_claim_policy":"No experimental activity is established until independent measurements are recorded and analyzed against predeclared criteria."
    }
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("schema_version") != 1:
            raise RuntimeError("Unsupported registry manifest schema")
        manifest=old
    else:
        manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return {"directory":str(directory.resolve()),"prediction_file":str((directory/"candidate_predictions.csv").resolve()),
            "measurement_file":str((directory/"experimental_measurements.csv").resolve()),"manifest":str(manifest_path.resolve())}

def _append_unique(path: Path, fields: list[str], rows: list[dict], id_field: str) -> tuple[int,int]:
    _csv_init(path,fields)
    existing={}
    hash_field = "record_sha256" if id_field == "prediction_record_id" else ("measurement_record_sha256" if id_field == "measurement_id" else None)
    with path.open(newline="",encoding="utf-8") as f:
        for old in csv.DictReader(f):
            if old.get(id_field): existing[old[id_field]]=old.get(hash_field,"") if hash_field else ""
    fresh=[]; skipped=0
    for row in rows:
        rid=str(row[id_field])
        if rid in existing:
            new_hash=row.get(hash_field,"") if hash_field else ""
            if existing[rid] and new_hash and existing[rid] != new_hash:
                raise RuntimeError(f"Immutable registry conflict for {id_field}={rid}")
            skipped+=1
            continue
        existing[rid]=row.get(hash_field,"") if hash_field else ""
        fresh.append(row)
    if fresh:
        with path.open("a",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            for row in fresh: w.writerow({k:row.get(k,"") for k in fields})
    return len(fresh),skipped

def register_candidates(input_csv: Path, directory: Path = DEFAULT_DIR, *, model_version: str,
                        prediction_run_id: str, prediction_timestamp_utc: str = "", target_structure_id: str = "",
                        target_structure_path: str = "", target_chain: str = "", target_site: str = "",
                        score_column: str = "Overall Score", score_name: str = "overall_score",
                        score_units: str = "unitless", score_direction: str = "higher_is_better",
                        estimated_error_column: str = "", estimated_error_units: str = "",
                        uncertainty_method: str = "", applicability_status: str = "not_assessed",
                        target_evidence_status: str = "not_assessed") -> dict:
    if not model_version.strip() or not prediction_run_id.strip():
        raise ValueError("model_version and prediction_run_id are required")
    if score_direction not in {"higher_is_better","lower_is_better","unknown"}:
        raise ValueError("score_direction must be higher_is_better, lower_is_better, or unknown")
    input_csv=Path(input_csv).resolve()
    if not input_csv.is_file(): raise FileNotFoundError(input_csv)
    df=pd.read_csv(input_csv,dtype=str,keep_default_na=False)
    if "Sequence" not in df.columns: raise ValueError("Input candidate CSV must contain a 'Sequence' column")
    if score_column not in df.columns: raise ValueError(f"Score column {score_column!r} not found. Available: {list(df.columns)}")
    source_hash=_sha_file(input_csv)
    target_hash=_sha_file(Path(target_structure_path).resolve()) if target_structure_path else ""
    stamp=_utc_now(); rows=[]
    for idx, raw in df.iterrows():
        seq="".join(str(raw["Sequence"]).upper().split())
        if not seq: raise ValueError(f"Empty sequence in source row {idx+2}")
        seq_hash=_sha_text(seq)
        candidate_id=_sha_text("|".join([seq_hash,target_structure_id,target_chain,target_site]))[:20]
        try: score=float(raw[score_column])
        except Exception as exc: raise ValueError(f"Non-numeric score in row {idx+2}, column {score_column}: {raw[score_column]!r}") from exc
        err=""
        if estimated_error_column:
            if estimated_error_column not in df.columns: raise ValueError(f"Estimated-error column not found: {estimated_error_column}")
            err_raw=raw[estimated_error_column]
            if err_raw != "": err=float(err_raw)
        rec_id=_sha_text("|".join([candidate_id,model_version,prediction_run_id,source_hash,str(idx+2)]))[:24]
        record={
            "prediction_record_id":rec_id,"candidate_id":candidate_id,"sequence":seq,"sequence_sha256":seq_hash,
            "sequence_length":len(seq),"model_version":model_version,"prediction_run_id":prediction_run_id,
            "prediction_timestamp_utc":prediction_timestamp_utc,"registry_ingest_timestamp_utc":stamp,
            "target_structure_id":target_structure_id,
            "target_structure_sha256":target_hash,"target_chain":target_chain,"target_site":target_site,
            "prediction_score_name":score_name,"prediction_score":score,"prediction_score_units":score_units,
            "score_direction":score_direction,"estimated_error":err,"estimated_error_units":estimated_error_units,
            "uncertainty_method":uncertainty_method,"applicability_status":applicability_status,
            "target_evidence_status":target_evidence_status,"source_file":str(input_csv),
            "source_file_sha256":source_hash,"source_row_number":idx+2,
            "source_row_json":json.dumps(raw.to_dict(),sort_keys=True),
        }
        canonical={k:("" if v is None else str(v)) for k,v in record.items() if k != "registry_ingest_timestamp_utc"}
        record["record_sha256"]=_sha_text(json.dumps(canonical,sort_keys=True,separators=(",",":")))
        rows.append(record)
    paths=initialize_registry(directory)
    n,skipped=_append_unique(Path(paths["prediction_file"]),PREDICTION_FIELDS,rows,"prediction_record_id")
    return {"registered":n,"duplicates_skipped":skipped,"source_rows":len(rows),**paths}

def add_measurement(directory: Path = DEFAULT_DIR, *, candidate_id: str, independent_experiment_id: str,
                    assay_name: str, endpoint_name: str, value: float, units: str,
                    replicate_id: str = "", source_reference: str = "",
                    blinded_to_prediction: str = "unknown", quality_control_status: str = "unknown",
                    success_criteria_id: str = "", notes: str = "") -> dict:
    paths=initialize_registry(directory)
    pred=pd.read_csv(paths["prediction_file"],dtype=str,keep_default_na=False)
    if candidate_id not in set(pred.get("candidate_id",[])):
        raise ValueError(f"candidate_id not found in frozen prediction registry: {candidate_id}")
    if blinded_to_prediction not in {"yes","no","unknown"}:
        raise ValueError("blinded_to_prediction must be yes, no, or unknown")
    if quality_control_status not in {"accepted","rejected","unknown"}:
        raise ValueError("quality_control_status must be accepted, rejected, or unknown")
    stamp=_utc_now()
    identity="|".join([candidate_id,independent_experiment_id,assay_name,endpoint_name,replicate_id,str(value),units,source_reference])
    mid=_sha_text(identity)[:24]
    row={"measurement_id":mid,"candidate_id":candidate_id,"independent_experiment_id":independent_experiment_id,
         "assay_name":assay_name,"endpoint_name":endpoint_name,"measured_activity_value":float(value),
         "measured_activity_units":units,"replicate_id":replicate_id,"measurement_timestamp_utc":stamp,
         "measurement_source_reference":source_reference,"blinded_to_prediction":blinded_to_prediction,
         "quality_control_status":quality_control_status,"success_criteria_id":success_criteria_id,"notes":notes}
    canonical={k:("" if v is None else str(v)) for k,v in row.items() if k != "measurement_timestamp_utc"}
    row["measurement_record_sha256"]=_sha_text(json.dumps(canonical,sort_keys=True,separators=(",",":")))
    n,skipped=_append_unique(Path(paths["measurement_file"]),MEASUREMENT_FIELDS,[row],"measurement_id")
    return {"registered_measurements":n,"duplicates_skipped":skipped,"measurement_id":mid,**paths}

def export_joined_view(directory: Path = DEFAULT_DIR) -> str:
    paths=initialize_registry(directory)
    pred=pd.read_csv(paths["prediction_file"],dtype=str,keep_default_na=False)
    meas=pd.read_csv(paths["measurement_file"],dtype=str,keep_default_na=False)
    out=pred.merge(meas,on="candidate_id",how="left",suffixes=("_prediction","_measurement"))
    dest=Path(directory)/"candidate_validation_joined_view.csv"
    out.to_csv(dest,index=False)
    return str(dest.resolve())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=["init","register-candidates","add-measurement","export","audit"])
    ap.add_argument("--directory",type=Path,default=DEFAULT_DIR)
    ap.add_argument("--input",type=Path)
    ap.add_argument("--model-version",default="")
    ap.add_argument("--prediction-run-id",default="")
    ap.add_argument("--prediction-timestamp-utc",default="")
    ap.add_argument("--target-structure-id",default="")
    ap.add_argument("--target-structure-path",default="")
    ap.add_argument("--target-chain",default="")
    ap.add_argument("--target-site",default="")
    ap.add_argument("--score-column",default="Overall Score")
    ap.add_argument("--score-name",default="overall_score")
    ap.add_argument("--score-units",default="unitless")
    ap.add_argument("--score-direction",default="higher_is_better")
    ap.add_argument("--estimated-error-column",default="")
    ap.add_argument("--estimated-error-units",default="")
    ap.add_argument("--uncertainty-method",default="")
    ap.add_argument("--applicability-status",default="not_assessed")
    ap.add_argument("--target-evidence-status",default="not_assessed")
    ap.add_argument("--candidate-id",default="")
    ap.add_argument("--experiment-id",default="")
    ap.add_argument("--assay-name",default="")
    ap.add_argument("--endpoint-name",default="")
    ap.add_argument("--value",type=float)
    ap.add_argument("--units",default="")
    ap.add_argument("--replicate-id",default="")
    ap.add_argument("--source-reference",default="")
    ap.add_argument("--blinded-to-prediction",default="unknown")
    ap.add_argument("--qc-status",default="unknown")
    ap.add_argument("--success-criteria-id",default="")
    ap.add_argument("--notes",default="")
    args=ap.parse_args()
    if args.command=="init": print(json.dumps(initialize_registry(args.directory),indent=2))
    elif args.command=="register-candidates":
        if args.input is None: ap.error("register-candidates requires --input")
        if not args.model_version or not args.prediction_run_id: ap.error("--model-version and --prediction-run-id are required")
        res=register_candidates(args.input,args.directory,model_version=args.model_version,
            prediction_run_id=args.prediction_run_id,prediction_timestamp_utc=args.prediction_timestamp_utc,
            target_structure_id=args.target_structure_id,
            target_structure_path=args.target_structure_path,target_chain=args.target_chain,target_site=args.target_site,
            score_column=args.score_column,score_name=args.score_name,score_units=args.score_units,
            score_direction=args.score_direction,estimated_error_column=args.estimated_error_column,
            estimated_error_units=args.estimated_error_units,uncertainty_method=args.uncertainty_method,
            applicability_status=args.applicability_status,target_evidence_status=args.target_evidence_status)
        print(json.dumps(res,indent=2))
    elif args.command=="add-measurement":
        required=[args.candidate_id,args.experiment_id,args.assay_name,args.endpoint_name,args.value,args.units]
        if any(x in (None,"") for x in required): ap.error("add-measurement requires candidate-id, experiment-id, assay-name, endpoint-name, value, and units")
        print(json.dumps(add_measurement(args.directory,candidate_id=args.candidate_id,
            independent_experiment_id=args.experiment_id,assay_name=args.assay_name,
            endpoint_name=args.endpoint_name,value=args.value,units=args.units,replicate_id=args.replicate_id,
            source_reference=args.source_reference,blinded_to_prediction=args.blinded_to_prediction,
            quality_control_status=args.qc_status,success_criteria_id=args.success_criteria_id,notes=args.notes),indent=2))
    elif args.command=="export": print(export_joined_view(args.directory))
    else:
        paths=initialize_registry(args.directory)
        pred=pd.read_csv(paths["prediction_file"],dtype=str,keep_default_na=False)
        meas=pd.read_csv(paths["measurement_file"],dtype=str,keep_default_na=False)
        errors=[]
        if pred["prediction_record_id"].duplicated().any(): errors.append("duplicate prediction_record_id")
        if meas["measurement_id"].duplicated().any(): errors.append("duplicate measurement_id")
        for _,r in pred.iterrows():
            if _sha_text(str(r["sequence"])) != str(r["sequence_sha256"]):
                errors.append(f"sequence hash mismatch: {r['prediction_record_id']}")
            rec=r.to_dict(); stored=rec.pop("record_sha256",""); rec.pop("registry_ingest_timestamp_utc",None)
            if _sha_text(json.dumps(rec,sort_keys=True,separators=(",",":"))) != stored:
                errors.append(f"prediction record hash mismatch: {r['prediction_record_id']}")
        for _,r in meas.iterrows():
            rec=r.to_dict(); stored=rec.pop("measurement_record_sha256",""); rec.pop("measurement_timestamp_utc",None)
            if _sha_text(json.dumps(rec,sort_keys=True,separators=(",",":"))) != stored:
                errors.append(f"measurement record hash mismatch: {r['measurement_id']}")
        unknown=set(meas["candidate_id"])-set(pred["candidate_id"])
        if unknown: errors.append(f"measurements reference unknown candidates: {len(unknown)}")
        result={"prediction_records":len(pred),"measurement_records":len(meas),"errors":errors,
                "status":"PASS" if not errors else "FAIL"}
        print(json.dumps(result,indent=2))
        if errors: raise SystemExit(2)

if __name__=="__main__": main()

