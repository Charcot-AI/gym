# Do LLMs Know How Sure They Are? Evaluating Forecast Uncertainty on Clinical Data

The paper compares 90% prediction intervals from eight language models
and three baselines against later laboratory measurements in 350 patients.
It reports a retrospective evaluation, not a training experiment.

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
manuscript, style, compiled bibliography and coordinates for the opening
figure. To compile the extracted bundle, run pdfLaTeX on `main.tex` until
references stabilize. No BibTeX run, Python scripts or data files are needed.
The CI paper job uploads the PDF and source bundle as the `gym-paper` artifact.

## Result inputs

The LaTeX tables and plots contain reviewed aggregate estimates, including
ranges and withheld cells under the small-count policy. The appendix lists
the two release digests. Building the paper does not re-run inference or
scoring. Patient records, individual forecasts and prompts remain private.
The opening illustration uses one public synthetic task and shows the
simulator's quantiles. Illustrative values do not enter the clinical results.

## Separate display tools

The [simulation summary](results/r1-v2/summary.json) and
[EpICL replicate table](../docs/epicl-finetune.md#replicates) remain
available separately. To generate their tables, run
`make -C paper build/r1-display.tex build/epicl-display.tex`.
Neither table enters the manuscript or the source bundle.

To render a separate public post-DP export, use its approval record's
digest, not a digest copied from the export:

```sh
make -C paper build/retrospective-display.tex PAPER_PYTHON=../.venv/bin/python \
  RETROSPECTIVE_EXPORT=/absolute/path/to/public-export.json \
  RETROSPECTIVE_APPROVED_SHA256="$APPROVED_SHA256"
```

The Python environment for a populated build needs `jsonschema`.
The validator (`uncertainty_export_contract.py`) and
[schema](contracts/uncertainty_public_export.schema.json) are vendored from
the data-lake repository under `src/voa_datalake/`; copy both together when updating
the contract. The [synthetic export](results/synthetic-retrospective-export.json)
exercises the same format but declares no real privacy mechanism or approval.
This tool does not change the paper. Do not put restricted inputs in this repository.

## Submission

The appendices include a datasheet, reproducibility record, access
conditions, and a draft NeurIPS paper checklist. Before submission, check
the final 2027 call and confirm the ethics and access statements.

[template]: https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets
