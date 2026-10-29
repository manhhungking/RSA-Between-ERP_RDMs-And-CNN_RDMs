# MATLAB/Python RSA scripts

Only two script groups are active.

## `Canonical_Eye0p80/`

The authoritative pipeline for the frozen Eye-0.80 EEG dataset:

1. `Build_Canonical_Eye0p80_AllSix.m` constructs all six participant-level RSA caches.
2. `Run_Canonical_Eye0p80_Inference.m` performs BY-FDR, temporal clusters, ROI contrasts, pretraining ΔRSA, peak, and coverage analyses.
3. `Validate_Canonical_Eye0p80.m` checks dimensions, cache equality, independent t statistics, BY decisions, and permutation controls.
4. `Generate_Canonical_RSA_Figures.m` and `Generate_Canonical_Tstat_Figures.m` create canonical figures without changing inference.
5. `Generate_JOV_Final_Handoff.m` builds manuscript-ready summaries and the explicitly exploratory 250–400-ms primary-model sensitivity.

BA scripts in this directory read frozen canonical caches and write only to the BA audit folder.

## `Integrity_Audit/`

Independent provenance and numerical controls for stimulus/RDM ordering, stored-RDM integrity, AlexNet–ImageNet deep-RDM reconstruction, EEG normalization, missing-bin handling, reliability, cache comparisons, and N300 reproducibility.

These scripts write to `RSA_Outputs/Integrity_Audit/`, which is local and Git-ignored. The canonical builder requires the four rebuilt AlexNet–ImageNet deep RDMs in `RSA_Outputs/Integrity_Audit/Full_Rebuild/`.

## Historical scripts

Former per-model, searchlight, legacy, condition-ROI, delta-RSA, notebook, and utility pipelines are not canonical dependencies. They remain locally in:

`Archive/Historical_Analyses_PreCanonicalEye0p80/`

Do not use archived scripts to generate manuscript values. Resolved historical discrepancies are documented in `JOV_RESEARCH_MASTER_HANDOFF.md`.

## Output rules

- Do not overwrite `Canonical_Eye0p80_2026/cache/` or `Statistics/` without an intentional full rebuild and refreshed provenance.
- Keep inference and figure export separable.
- Preserve N=34, 5/17/49 layers, −100:4:596 ms, and the established correction families.
- Never infer condition differences from nonidentical condition-specific significance masks.
