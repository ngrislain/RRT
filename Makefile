PANDOC ?= pandoc
PANDOC_FLAGS := --from=markdown+tex_math_dollars --standalone --toc --toc-depth=2 \
	--resource-path=docs
CONVERGENCE_DOC := docs/convergence.md
CONVERGENCE_FIGURES := docs/convergence/figures/credit-segments.svg \
	docs/training/figures/next-byte.svg docs/training/figures/score-credit.svg

.PHONY: docs pdf html
.DELETE_ON_ERROR:

docs: pdf html

pdf: output/convergence.pdf

html: output/convergence.html

output/convergence.pdf: $(CONVERGENCE_DOC) $(CONVERGENCE_FIGURES) Makefile | output
	$(PANDOC) $(PANDOC_FLAGS) --to=latex --output="$@" "$<"

output/convergence.html: $(CONVERGENCE_DOC) $(CONVERGENCE_FIGURES) Makefile | output
	$(PANDOC) $(PANDOC_FLAGS) --to=html5 --math-method=mathml --embed-resources \
		--fail-if-warnings --output="$@" "$<"

output:
	mkdir -p "$@"
