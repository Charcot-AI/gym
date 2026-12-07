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
make -C paper bundle
```

The Marimba build layout produces `paper/build/main.pdf` and an arXiv source
bundle at `paper/build/arxiv-source.tar.gz`. The bundle includes the
manuscript, references, style, compiled bibliography, and generated plot
coordinates and table rows. The synthetic results use the committed
[R1-v2 summary](results/r1-v2/summary.json) and
[EpICL replicate table](../docs/epicl-finetune.md#replicates). The
[pre-repair summary](results/r1/summary.json) remains separate, and real-data
estimates are pending. The CI paper job
builds both and uploads them as the `gym-paper` artifact.

[template]: https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets
