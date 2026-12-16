.PHONY: setup test demo figures report
setup: ; uv sync
test: ; uv run pytest -q
demo: ; uv run python -m portsar.demo --date 2024-06-15
figures: ; uv run python report/figures.py
report: ; cd report && tectonic main.tex
