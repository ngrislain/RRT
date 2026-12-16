PANDOC ?= pandoc
PANDOC_FLAGS := --from=markdown+tex_math_dollars --standalone
CONVERGENCE_DOC := docs/convergence.md

.PHONY: docs pdf html
.DELETE_ON_ERROR:

docs: pdf html

pdf: output/convergence.pdf

html: output/convergence.html

output/convergence.pdf: $(CONVERGENCE_DOC) Makefile | output
	$(PANDOC) $(PANDOC_FLAGS) --to=latex --output="$@" "$<"

output/convergence.html: $(CONVERGENCE_DOC) Makefile | output
	$(PANDOC) $(PANDOC_FLAGS) --to=html5 --math-method=mathml \
		--fail-if-warnings --output="$@" "$<"

output:
	mkdir -p "$@"
