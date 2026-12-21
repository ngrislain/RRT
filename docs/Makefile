PANDOC ?= pandoc
PANDOC_FLAGS := --from=markdown+tex_math_dollars+rebase_relative_paths --standalone --toc --toc-depth=2
SOURCES := $(shell find . -type f -name '*.md' | sort)
ASSETS := $(shell find . -type f -path '*/figures/*.svg')
# Select leading YAML blocks; Pandoc validates the metadata when it builds the page.
PDF_SOURCES := $(shell awk '\
	FNR == 1 { in_header = /^---[[:space:]]*$$/; has_metadata = 0; next } \
	FNR == 2 && !NF { in_header = 0 } \
	in_header && /^(---|[.][.][.])[[:space:]]*$$/ { \
		if (has_metadata) print FILENAME; \
		in_header = 0 \
	} \
	in_header && /^[[:space:]]*([{]|[^\#[:space:]].*:([[:space:]]|$$))/ { has_metadata = 1 } \
	' $(SOURCES))
LATEX := $(SOURCES:./%.md=../output/%.tex)
PDF := $(PDF_SOURCES:./%.md=../output/%.pdf)
HTML := $(SOURCES:./%.md=../output/%.html)

# Run Pandoc from the mirrored output directory so it can rebase links and
# figures against the Markdown source. Each stem component adds one level up.
PANDOC_SOURCE = $(shell printf '%s\n' "$*" | awk -F/ \
	'{ for (level = 1; level <= NF; level++) printf "../"; print "docs/" $$0 ".md" }')
PANDOC_EXPORT = cd "$(@D)" && $(PANDOC) $(PANDOC_FLAGS) --output="$(@F)" "$(PANDOC_SOURCE)"
EXPORT_DEPS := Makefile $(ASSETS)

.PHONY: docs latex pdf html
.DELETE_ON_ERROR:

docs: latex pdf html

latex: $(LATEX)

pdf: $(PDF)

html: $(HTML)

$(LATEX): ../output/%.tex: ./%.md $(EXPORT_DEPS)
	@mkdir -p "$(@D)"
	$(PANDOC_EXPORT) --to=latex

$(PDF): ../output/%.pdf: ./%.md $(EXPORT_DEPS)
	@mkdir -p "$(@D)"
	$(PANDOC_EXPORT) --to=latex

$(HTML): ../output/%.html: ./%.md $(EXPORT_DEPS)
	@mkdir -p "$(@D)"
	$(PANDOC_EXPORT) --to=html5 --math-method=mathml --embed-resources --fail-if-warnings
