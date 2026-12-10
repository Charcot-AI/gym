PDF := build/main.pdf
PUBLIC_SOURCES := main.tex neurips_2026.sty appendices.tex checklist.tex
BUNDLE := build/arxiv-source.tar.gz
R1_DISPLAY := build/r1-display.tex
EPICL_DISPLAY := build/epicl-display.tex
RETROSPECTIVE_DISPLAY := build/retrospective-display.tex
DISPLAY := $(R1_DISPLAY) $(EPICL_DISPLAY) $(RETROSPECTIVE_DISPLAY)

.PHONY: all arxiv bundle clean
.DELETE_ON_ERROR:

all: $(PDF)

build/synthetic-forecasts.json: r1_display.py results/r1-v2/summary.json aggregate_results.py
	mkdir -p build
	python3 $< $(word 2,$^) $@ --normalize

build/synthetic-epicl.json: epicl_display.py ../docs/epicl-finetune.md aggregate_results.py
	mkdir -p build
	python3 $< $(word 2,$^) $@ --normalize

$(R1_DISPLAY): r1_display.py build/synthetic-forecasts.json
	python3 $^ $@ --aggregate

$(EPICL_DISPLAY): epicl_display.py build/synthetic-epicl.json
	python3 $^ $@ --aggregate

$(RETROSPECTIVE_DISPLAY): aggregate_results.py results/retrospective.json
	mkdir -p build
	python3 $^ $@

$(PDF): $(PUBLIC_SOURCES) refs.bib $(DISPLAY) Makefile
	mkdir -p build
	latexmk -pdf -bibtex -Werror -interaction=nonstopmode -halt-on-error -outdir=build main.tex
	grep -E '(^|[[:space:]])Warning([[:space:]:]|--)|^(Overfull|Underfull) ' build/main.log build/main.blg; test $$? -eq 1

bundle: arxiv

arxiv: $(BUNDLE)

$(BUNDLE): $(PDF) $(PUBLIC_SOURCES) $(DISPLAY) Makefile
	tar -czf $@ $(PUBLIC_SOURCES) -C build main.bbl $(notdir $(DISPLAY))

clean:
	rm -rf build
