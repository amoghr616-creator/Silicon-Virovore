Phase 5 predictive extensions
==============================

New module:
  prototype4/phase5_predictive_extensions.py

Run one track at a time from the project root:

1) PEPBI retrospective interface-feature predictive value:
   python3 -m prototype4.phase5_predictive_extensions --track rifpv

2) SKEMPI broad 242-cycle family-held-out comparison:
   python3 -m prototype4.phase5_predictive_extensions --track family

3) SKEMPI single-mutation impact / hotspot-proxy transfer:
   python3 -m prototype4.phase5_predictive_extensions --track hotspot

All tracks:
   python3 -m prototype4.phase5_predictive_extensions --track all

Outputs:
  prototype4/results/phase5/predictive_extensions/

Scientific boundaries:
- PEPBI interface descriptors originate from bound complexes. P5-A is retrospective.
- SKEMPI is historical family-held-out evaluation, not prospective validation.
- The hotspot-proxy track uses ddG >= 1.0 kcal/mol as an operational high-impact
  mutation label. It does not prove HERV-K Env Arg203/Arg205 is a hotspot.
- None of these computational benchmarks establishes biological activity of
  newly generated candidates. That requires independent experimental evidence.
- P1-P4 source and candidate-generation fitness files are not modified.
