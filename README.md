# ADMET JCIM Maintenance Package

This repository is a clean local package for the JCIM maintenance manuscript
stored nearby as `JCIM-CL—ADMET.pdf`.

It collects the code and paper-facing artifacts that are directly relevant to
the temporal QSAR maintenance benchmark:

- `JCIM-CL—ADMET.pdf`: current manuscript PDF
- `jcim_admet_maintenance.tex`: manuscript source
- `jcim_admet_maintenance.bib`: bibliography source
- `figures/`: exported paper figures used by the manuscript
- `qsar-maintenance-benchmark/`: benchmark code, configs, scripts, package code,
  and analysis summaries needed for the paper figures and tables

This package intentionally excludes:

- unrelated projects in the workspace
- full raw run directories and transient experiment outputs
- LaTeX auxiliary build files
- supplementary submission bundles not needed for the main code package

Recommended entry points:

- benchmark overview: `qsar-maintenance-benchmark/README.md`
- figure generation scripts: `qsar-maintenance-benchmark/scripts/`
- paper figure assets: `figures/`

The repository root is placed next to the manuscript PDF under:

- `E:\\单细胞+持续学习\\admet`
