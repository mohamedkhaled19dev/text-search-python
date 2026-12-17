PYTHON ?= python3

check:
	$(PYTHON) -m unittest discover -s tests -t . -v

demo:
	$(PYTHON) -m textsearch docs "binary search tree"

clean:
	rm -rf __pycache__ textsearch/__pycache__ tests/__pycache__

.PHONY: check demo clean
