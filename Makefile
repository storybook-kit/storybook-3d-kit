# The checks CI runs (.github/workflows/ci.yml), so a green local run predicts a green CI run.
# Needs the locked environment: uv sync --locked --no-default-groups
PY ?= .venv/bin/python
.PHONY: verify syntax test wheel

verify: syntax test wheel

syntax:
	$(PY) -c 'import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]' $$(git ls-files '*.py')
	for f in $$(git ls-files '*.js' '*.mjs'); do node --check "$$f" || exit 1; done
	sh -n tools/q

# Renders go through tools/q, which uses a machine-wide queue when one is configured and runs directly otherwise.
test:
	tools/q $(PY) -m unittest discover -s tests -v

# The wheel tools/release.py publishes builds byte for byte the same twice, and holds every module and console
# script pyproject.toml ships.
wheel:
	$(PY) tools/wheelcheck.py
