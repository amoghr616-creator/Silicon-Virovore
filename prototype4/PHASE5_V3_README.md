# Phase 5 V3 targeted experiments

This extension adds two offline experiments without modifying P1-P4 or candidate-generation fitness.

## P5-A sequence-similarity-cluster holdout

Run:

```bash
python3 -m prototype4.phase5_v3 --track accuracy-cluster
```

The implementation uses connected components of normalized global Levenshtein similarity:
`1 - edit_distance / max(sequence_lengths)`. This is explicitly an edit-similarity measure, not BLAST percent identity. Thresholds 70% and 80% are sensitivity settings. With only 12 unique PEPBI peptides, the number of resulting clusters is small; the result is a stress test, not broad peptide-space validation. Group-weighted Ridge weights training observations by binding-group size while the outer split is by similarity cluster.

The script also calculates paired group-bootstrap intervals and exact sign-flip tests for the previously completed binding-group holdout, if its group-metrics CSV is present.

## P5-H hotspot-proxy sensitivity and continuous impact

Run:

```bash
python3 -m prototype4.phase5_v3 --track hotspot-v3
```

It evaluates operational labels at ddG thresholds 0.5, 1.0, 1.5 and 2.0 kcal/mol using family-held-out prediction. The 1.0 threshold is primary; the others are sensitivity analyses. It also fits continuous ddG Ridge models using 8 chemistry descriptors and 8 chemistry + 6 location indicators (14 total), as defined by the current feature builder. Interaction features are not silently counted as part of this 14-feature model.

These SKEMPI analyses are mutation-impact benchmarks, not validation of HERV-K Env Arg203/Arg205 or of activity of designed peptides.
