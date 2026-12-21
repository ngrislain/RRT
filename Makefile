PANDOC ?= pandoc
PANDOC_FLAGS := --from=markdown+tex_math_dollars --standalone --toc --toc-depth=2 \
	--resource-path=docs
DOC_NAMES := report research-notes
REPORT_FIGURES := docs/figures/input-step.svg docs/figures/countdown-accumulator.svg \
	docs/figures/nand-from-stop.svg docs/figures/next-byte.svg docs/figures/credit-segments.svg \
	docs/figures/buffered-rounds.svg

.PHONY: docs pdf html
.DELETE_ON_ERROR:

docs: pdf html

pdf: $(DOC_NAMES:%=output/%.pdf)

html: $(DOC_NAMES:%=output/%.html)

$(DOC_NAMES:%=output/%.pdf): output/%.pdf: docs/%.md Makefile | output
	$(PANDOC) $(PANDOC_FLAGS) --to=latex --output="$@" "$<"

$(DOC_NAMES:%=output/%.html): output/%.html: docs/%.md Makefile | output
	$(PANDOC) $(PANDOC_FLAGS) --to=html5 --math-method=mathml --embed-resources \
		--fail-if-warnings --output="$@" "$<"

output/report.pdf output/report.html: $(REPORT_FIGURES)

output:
	mkdir -p "$@"
