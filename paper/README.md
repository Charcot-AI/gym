# Charcot Gym uncertainty paper

The manuscript is a draft for an arXiv preprint ahead of a planned NeurIPS
2027 Datasets & Benchmarks submission. It uses the official [NeurIPS 2026
Evaluations & Datasets template][template] in `eandd,preprint` mode because
the 2027 template was unavailable when the draft was prepared. The vendored
`neurips_2026.sty` differs from upstream only in trailing whitespace.
Recheck the track name and submission format when the 2027 call opens.

## Build

Install Make, Python 3, latexmk, and TeX Live with pdfLaTeX and BibTeX. On Ubuntu, the
`latexmk`, `texlive-latex-extra`, and `texlive-fonts-recommended` packages
provide the build dependencies.

From the repository root:

```sh
make -C paper arxiv
```

The build produces `paper/build/main.pdf` and an arXiv source
bundle at `paper/build/arxiv-source.tar.gz`. The bundle includes the
manuscript, style, compiled bibliography, and generated plot coordinates
and table rows. The figures are drawn by TikZ from the included LaTeX
sources. To compile the extracted bundle, run pdfLaTeX on main.tex twice;
no BibTeX run, Python scripts, or data files are needed. The synthetic results
use the committed [later simulation summary](results/r1-v2/summary.json) and
[EpICL replicate table](../docs/epicl-finetune.md#replicates). The
[earlier simulation summary](results/r1/summary.json) remains separate. The CI paper job
builds both and uploads them as the `gym-paper` artifact.

## Result inputs

The build converts the two synthetic sources into
`paper/build/synthetic-forecasts.json` and `paper/build/synthetic-epicl.json`.
The figure and tables read these files and
[`results/retrospective.json`](results/retrospective.json) using the
same [aggregate schema](aggregate-results.schema.json).

A result row describes one model, target, and population. Each metric
records an estimate, an optional released count, and an optional interval
`[lower, upper]`. Use null for unavailable fields. Use one unit and
interval definition per metric name; label different interval methods or
levels explicitly when comparing them. The coverage plot reads the exact
metric name `90% interval coverage` and expects proportions between zero
and one. No data are needed to build: the tracked retrospective input has
status `pending` and no rows, which produces TODOs.

After disclosure review, replace that input with the approved aggregate
document (`split: "retrospective"`, `status: "available"`) and rebuild.
Do not copy any patient-level inputs into the repository or source bundle.
The schema and build checks do not establish disclosure approval or
differential privacy.

## Submission

The appendices include a datasheet, reproducibility record, access
conditions, and a draft NeurIPS paper checklist. Before submission, check
the final 2027 call, confirm the ethics and access statements, and supply
the permanent reviewer-accessible synthetic release and its Croissant
metadata if required. The [2026 hosting rules][hosting] require valid
Croissant metadata and reviewer access for contributed datasets.

[template]: https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets
[hosting]: https://neurips.cc/Conferences/2026/EvaluationsDatasetsHosting
