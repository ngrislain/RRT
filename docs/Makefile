PANDOC ?= pandoc
PANDOC_FLAGS = --from=markdown+tex_math_dollars --standalone --toc --toc-depth=2 \
	--resource-path="$(<D):." --lua-filter=export-links.lua
SOURCES := $(shell find . -type f -name '*.md' | sort)
ASSETS := $(shell find . -type f -name '*.svg')
LATEX := $(SOURCES:./%.md=../output/%.tex)
PDF := $(SOURCES:./%.md=../output/%.pdf)
HTML := $(SOURCES:./%.md=../output/%.html)

.PHONY: docs latex pdf html
.DELETE_ON_ERROR:

docs: latex pdf html

latex: $(LATEX)

pdf: $(PDF)

html: $(HTML)

$(LATEX): ../output/%.tex: ./%.md Makefile export-links.lua $(ASSETS)
	@mkdir -p "$(@D)"
	$(PANDOC) $(PANDOC_FLAGS) --to=latex --output="$@" "$<"

$(PDF): ../output/%.pdf: ./%.md Makefile export-links.lua $(ASSETS)
	@mkdir -p "$(@D)"
	$(PANDOC) $(PANDOC_FLAGS) --to=latex --output="$@" "$<"

$(HTML): ../output/%.html: ./%.md Makefile export-links.lua $(ASSETS)
	@mkdir -p "$(@D)"
	$(PANDOC) $(PANDOC_FLAGS) --to=html5 --math-method=mathml --embed-resources \
		--fail-if-warnings --output="$@" "$<"
