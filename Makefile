.PHONY: docs pdf html force-docs

docs:
	$(MAKE) -C docs pdf html

pdf html:
	$(MAKE) -C docs $@

output/%: force-docs
	$(MAKE) -C docs "../$@"

force-docs:
