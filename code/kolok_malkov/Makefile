PYTHON ?= python
REPORT := ../../latex-report/kolok_malkov
.PHONY: all model test figures report clean
.NOTPARALLEL:
all: model test figures report

model:
	$(PYTHON) generate_cases.py
	$(PYTHON) run_model.py

test:
	$(PYTHON) run_tests.py

figures: model
	$(PYTHON) build_figures.py

report:
	cd $(REPORT) && latexmk -xelatex -interaction=nonstopmode -halt-on-error rpz.tex

clean:
	cd $(REPORT) && latexmk -c rpz.tex
