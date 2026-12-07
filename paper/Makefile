PDF := build/main.pdf
PUBLIC_SOURCES := main.tex refs.bib neurips_2026.sty
BUNDLE := build/arxiv-source.tar.gz

.PHONY: all bundle clean
.DELETE_ON_ERROR:

all: $(PDF)

$(PDF): $(PUBLIC_SOURCES)
	mkdir -p build
	latexmk -pdf -bibtex -Werror -interaction=nonstopmode -halt-on-error -outdir=build main.tex

bundle: $(BUNDLE)

$(BUNDLE): $(PDF) $(PUBLIC_SOURCES)
	tar -czf $@ $(PUBLIC_SOURCES) -C build main.bbl

clean:
	rm -rf build
