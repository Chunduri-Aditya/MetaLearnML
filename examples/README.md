# Examples

## The page: `app.py`

A Streamlit page on the v2 engine. Start it from the repository root and open
http://localhost:8501:

```bash
make ui
```

Pick the bundled iris sample or upload a CSV, choose the target column and press
**Run search**. The page shows the winner, its test score and the ranked candidates as a
table and a chart. Under them you can upload new rows and download them with their predictions.
It runs the same search as `python main.py --autopilot` and writes its
report to `experiments/reports/` and the selected pipeline to `saved_models/`.

## The sample: `data/iris.csv`

The 150 row iris table from scikit-learn, with the target column `species`. The README quick
start and the page both use it.

## Older scripts

The other scripts in this folder come from the first version of the project. The engine,
the command line and the page do not use them.

`cleanup_agent.py` deletes and moves files of this repository unless it is started with
`--dry-run`. Do not run it without that flag.
