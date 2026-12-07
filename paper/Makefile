PDF := build/main.pdf
PUBLIC_SOURCES := main.tex refs.bib neurips_2026.sty
BUNDLE := build/arxiv-source.tar.gz
R1_DISPLAY := build/r1-display.tex
EPICL_DISPLAY := build/epicl-display.tex

.PHONY: all bundle clean
.DELETE_ON_ERROR:

all: $(PDF)

$(R1_DISPLAY): r1_display.py results/r1-v2/summary.json
	mkdir -p build
	python3 $^ $@

$(EPICL_DISPLAY): epicl_display.py ../docs/epicl-finetune.md
	mkdir -p build
	python3 $^ $@

$(PDF): $(PUBLIC_SOURCES) $(R1_DISPLAY) $(EPICL_DISPLAY)
	mkdir -p build
	latexmk -pdf -bibtex -Werror -interaction=nonstopmode -halt-on-error -outdir=build main.tex

bundle: $(BUNDLE)

$(BUNDLE): $(PDF) $(PUBLIC_SOURCES) $(R1_DISPLAY) $(EPICL_DISPLAY)
	tar -czf $@ $(PUBLIC_SOURCES) -C build main.bbl r1-display.tex epicl-display.tex

clean:
	rm -rf build
