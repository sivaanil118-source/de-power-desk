# Running the project

Extract the archive. Open a terminal in the folder containing README.md. Create an isolated Python 3.12 environment.

- macOS or Linux — run `python3.12 -m venv .venv` then `source .venv/bin/activate`. If LightGBM reports missing libomp on macOS, install the OpenMP runtime with `brew install libomp` if using Homebrew.
- Windows PowerShell — run `py -3.12 -m venv .venv` then `.\.venv\Scripts\Activate.ps1`. If activation is restricted use `.\.venv\Scripts\python.exe` in place of python below.

~~~sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m powerdesk.pipeline --demo --extended
python -m powerdesk.pipeline --start 2024-07-01 --test 2025-01-01 --end 2025-02-01
python -m powerdesk.pipeline
python -m powerdesk.pipeline --skip-download --sensitivity
python -m powerdesk.publish
~~~

The first full download takes several minutes because SMARD serves one file per series per week. Later runs reuse data/raw.

The short live run is a connectivity check. Dates use Berlin time with an exclusive end. The demo fixes its own dates. Use --no-lgbm to isolate the linear model. Add --extended for renewable forecasts and weekly load. Reuse an identical date range and feature mode with --skip-download. Delete the relevant local raw cache to fetch corrected historical data.

## Before reporting results

1. Check missing_fraction.csv and annual.csv. Compare a winter hour and summer hour to the source portal in local time. If a series is empty, check the filter and region in data/smard.py and config.py. After HTTP 429 wait before retrying.
2. Count the rows in daily.csv and explain excluded dates. Compare models on identical dates. Inspect days when naive beats ARX. Check that the perfect schedule bounds each daily margin.
3. Distinguish the requested range from observed coverage. Save run.txt and the package list from python -m pip freeze. Preserve the matching processed data privately.
4. Only after verification publish the run with python -m powerdesk.publish (newest SMARD run) or python -m powerdesk.publish results/SMARD/<mode-dates>/<timestamp>. It writes docs/RESULTS.md, docs/figures and docs/results, and rewrites the results block of README.md. Read the generated sentences against the CSV files. Adverse findings stay in.
5. Commit and push README.md and docs/ (in GitHub Desktop: tick both, write a summary such as "Publish 2025 results", Commit, Push origin). Open the repository page and check that the figures display.
