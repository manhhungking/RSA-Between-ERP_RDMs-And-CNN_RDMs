# MATLAB analysis scripts

The six `<Model>-<Dataset>` directories are the primary RSA pipeline. Each
contains one FDR time-course script and one time-only cluster-permutation
script. The FDR scripts use the Benjamini–Yekutieli (`'dep'`) correction.

- `Delta_RSA/`: Places365-minus-ImageNet analyses and neural-alignment output.
- `utilities/`: small validation and figure-regeneration helpers.
- `legacy/`: older exploratory variants retained for reference; these are not
  part of the primary six-model pipeline.

Primary scripts resolve their output directory from their own file location
and write to the repository-level `RSA_Outputs/` tree. The six essential MAT
caches live locally in `RSA_Outputs/cache/`; they are ignored by Git because
of their size but remain available to every primary analysis script.
