# Meuse River Analysis

A Python pipeline for comparing river measurements from France, Belgium and the Netherlands during the July 2021 flood and summer 2022 drought. It aligns units and timestamps, checks station matches, flags suspect readings and evaluates ways to fill gaps.

## Quick start

Use Python 3.11 or newer. The tests use synthetic observations and need no external data.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## Run the analysis

Supply your own authorized copy of the input data. For all seven stages, place `Meuse_data_package.zip` at the repository root. To start at stage 3, put the prepared national files in `data/01-raw/` instead.

- `belgique_clean.csv`
- `france_hydrological_data.csv`
- `meuse_NL_harmonized.csv`

```sh
python run_pipeline.py
```

The archive takes priority when both inputs are present. Without it, missing French source metadata stays blank. Use `--from-stage` and `--to-stage` to rerun selected stages once their inputs exist.

The final table in `data/06-Final/measurements_imputed.csv` keeps validated measurements in `value`, estimates and observations in `value_imputed`, and flags estimates with `is_imputed`. Tables and figures go to `data/07-questions/`. The audit log is in `logs/provenance.jsonl`.

Source data, generated results and course reports are excluded from this repository.
