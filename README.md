# CEEW Household Energy Intelligence

## Objective
Transform the CEEW India Residential Energy Survey (IRES) 2020 into a clean,
analysis-ready dataset, evaluate household electricity-bill models, and provide
survey-based comparisons through an interactive dashboard.

## Data Source
India Residential Energy Survey (IRES) 2020 by the Council on Energy, Environment and Water (CEEW),
published on Harvard Dataverse (doi:10.7910/DVN/AHFINM). A structured CSV with 14,851 households and
517 columns. Full description: [docs/dataset_description.md](docs/dataset_description.md).

## ETL Workflow
![ETL flow](docs/etl_flow_diagram.png)

`run_etl_pipeline()` in `src/ceew_energy/pipeline.py` runs:
**extract() -> transform() -> generate_reports() -> load()**. Run it with
`python pipeline.py` or the installed `ceew-etl` command.

## Final architecture

1. **ETL and data processing:** clean the raw survey, create derived fields,
   and generate analysis-ready data and reports.
2. **Machine learning:** estimate average monthly electricity bills and report
   validation results. Billed-unit coverage and state-held-out performance do
   not currently support a responsible consumption-prediction feature.
3. **Energy intelligence and dashboard:** a Flask application serves
   server-rendered HTML templates and responsive CSS for estimates, survey
   comparisons, meter calculations, and model limitations.

## Project Structure
```
CEEW_Energy_ETL/
├── raw_data/        original CSV + the copy saved by extract()
├── screenshots/     evidence screenshots
├── output/          analysis-ready dataset + pipeline log
├── src/
│   └── ceew_energy/
│       ├── etl/     one module per team member
│       ├── ml/      benchmarks and dashboard models
│       ├── web/     Flask factory, routes, services, templates, CSS
│       ├── paths.py shared repository data paths
│       └── pipeline.py
├── docs/            dataset description, flow diagram, transformation notes
├── notebooks/       EDA and ML analysis notebooks
├── reports/         survey outputs and model evaluation reports
├── scripts/         developer utilities, including staged ETL checks
├── tests/            ETL, model, and dashboard tests
├── app.py            Flask development entry point
├── pipeline.py       backwards-compatible ETL entry point
├── README.md
├── pyproject.toml
└── requirements.txt
```

## How to run
```
python -m venv .venv
```

Activate the environment (`.\.venv\Scripts\Activate.ps1` in Windows
PowerShell, or `source .venv/bin/activate` on macOS/Linux), then run:
```
python -m pip install -e .
python pipeline.py
```
Python 3.12 is the tested runtime used by CI and Docker.
Run a staged team-member ETL check with `python -m scripts.check_member N`,
replacing `N` with a member number from 1 to 5.

## Docker
```
docker build -t ceew-energy-intelligence .
docker run --rm -p 5000:5000 ceew-energy-intelligence
```

## Experimental ML benchmark

The Phase 3 household-bill experiments are separate from the ETL pipeline. To
reproduce the CatBoost/XGBoost comparison, install the development dependencies
and run:
```
python -m pip install -e . -r requirements-dev.txt
python -m ceew_energy.ml.benchmark_models --folds 5
```
The benchmark uses fold-contained preprocessing and reports shuffled and
state-held-out cross-validation; it does not use the previously inspected test
split. See [the benchmark report](reports/model_benchmark_report.md) for results,
caveats, and error analysis. Machine-readable outputs are written to
`output/ml_preprocessed/`.

## Household energy dashboard

Train the lightweight dashboard models and launch the Flask app from the
repository root:
```
python -m ceew_energy.ml.dashboard_models
python app.py
```
Open `http://127.0.0.1:5000/` in a browser. The interface uses Flask, Jinja
templates, and local HTML/CSS assets; no separate frontend build step is needed.
The dashboard supports profile-based monthly bill estimates and household
comparisons. It reports an exploratory billed-units model evaluation but
intentionally does not expose consumption predictions: billed-unit coverage is
limited and varies substantially by state, and held-out-state validation must
be credible before estimates are enabled. The survey is not current billing
data. Household comparisons are unweighted until the survey-weighting scheme
has been verified.

The bill form blocks inconsistent profiles, labels profile confidence,
uses home ownership, bedrooms, and additional appliance inputs, and shows the
point estimate with its cross-validated residual range below it. The profile
intentionally does not ask for district; it uses state-level location and
retains district only for held-out-area validation. Appliance counts not
applicable to non-owners are treated as zero rather than imputed as typical
ownership. The dashboard compares the estimated electricity share of monthly
expenditure with the state median and shows median bills by reported grid
availability.
The model uses absolute-error loss to target typical (median-style) bill
estimates. It reports both unweighted and `sw_state`-weighted validation when
that field is available; confirm the official weight definition before making
population-representative claims. Validation includes shuffled, state-held-out,
and district-held-out folds. Area-held-out errors remain substantially higher,
so a low-confidence profile or wide range should not be treated as a precise
bill claim. The dashboard floors negative model outputs at ₹0; this is a
physical-boundary safeguard, not an accuracy improvement.

The dashboard also uses the survey's appliance-hours fields and creates an
estimated daily load with nominal wattage assumptions (ceiling fan 75 W, table
fan 50 W, cooler 200 W, TV 100 W, and water pump 750 W). This is a rough
modelling feature, not measured household kWh; only the first three fan-hours
are represented in the source survey. Raw-bill and `log1p`-bill training are
compared alongside the existing feature baseline; the dashboard selects the
lowest state-held-out MAE candidate. Existing XGBoost and CatBoost comparisons
remain in the benchmark report.

Four exploratory K-Means profiles use appliance ownership and usage, not bill
amounts. Their bill medians are descriptive sample comparisons, not validated
demographic segments. The bill form also shows one-at-a-time usage what-if
comparisons ranked by predicted bill change; these are model sensitivities, not
causal savings estimates or guarantees. Rebuild model artifacts with
`python -m ceew_energy.ml.dashboard_models` before launching the app after updating code.
The Flask dashboard is organized as an application factory and blueprint under
`src/ceew_energy/web/`; business calculations are kept out of the templates.
The predicted-bill range marker follows the estimate's position within its
indicative interval. A daily appliance-load breakdown uses the same nominal
wattage assumptions as the load KPI; refrigerator load is marked unavailable
because the survey has no refrigerator operating-hours field. Household
comparisons show all four cluster profiles in the methodology section and
identify the current profile alongside its estimate.

The meter calculator section calculates usage between two user-entered readings
and estimates the energy charge using a flat per-kWh rate. It does not connect
to a utility, save readings, or account for fixed charges, taxes, subsidies, or
tariff slabs; the 30-day figure is a projection from the entered period's
average daily use, not a utility bill.

## Tests and lint
```
python -m pip install -e . -r requirements-dev.txt
python -m pytest -q
python -m flake8 .
```

## List of Transformations
Details and reasons are in [docs/transformations.md](docs/transformations.md).
1. Rename columns  2. Remove duplicates  3. Remove empty columns  4. Standardise text
5. Convert dates  6. Change data types  7. Replace "don't know" codes  8. Validation / remove invalid values
9. Cap outliers  10. Handle missing values  11. Calculated columns  12. Categories  13. Ranking  14. Sort

## Reports Generated (in `reports/`)
| File | Content |
|------|---------|
| cleaned_data.csv | complete cleaned dataset |
| summary_statistics.csv | count, mean, min, max etc. of key columns |
| state_wise_report.csv | households, spending, bills and house ownership per state, ranked |
| top10_districts_by_elec_bill.csv | 10 districts with the highest average bill |
| bottom10_districts_by_elec_bill.csv | 10 districts with the lowest average bill |
| income_category_report.csv | spending and bills by income category |
| household_size_report.csv | small / medium / large households |
| monthly_interview_report.csv | interviews and average bill per month |
| remaining_missing_values_report.csv | columns that still have gaps (mostly "not applicable" questions) |

`output/` also holds `analysis_ready_data.csv.gz` and `pipeline_log.txt`.

## Challenges Faced
- 517 columns, 190 of them almost empty.
- Dates written in two formats (`12/18/2019` and `12-10-2019`).
- Survey codes 88 and 99 mean "don't know" and looked like real numbers.
- Extreme values, for example a land area above 100 million sq ft.
- Many blanks are not errors: a household without an AC is never asked AC questions, so those blanks were kept.
- Working as five people on one repository (branches, pull requests, merge order).

## Learning Outcomes
*(edit in your own words)*
- Building a modular ETL pipeline with extract, transform and load functions.
- Cleaning real survey data with pandas.
- Telling apart missing data that should be filled from data that is missing by design.
- Using Git branches, pull requests and code review in a team.

## Future Improvements
- [Implemented] Preserve supported survey weights (`sw_state` / `sw_dist`) in SQLite
  and report exports, with unweighted fallbacks until the official codebook's
  weight hierarchy is confirmed.
- Use the official codebook to label every coded column.
- Load the result into a database instead of CSV files.
- Add charts to the reports and schedule the pipeline to run automatically.

## Team
| Member | Part | File |
|--------|------|------|
| 1 | Extract, validation, project setup | etl/extract_step.py |
| 2 | Structural cleaning | etl/member2_structural_cleaning.py |
| 3 | Missing and invalid values, outliers | etl/member3_missing_invalid.py |
| 4 | Features, categories, ranking | etl/member4_features.py |
| 5 | Reports and load | etl/member5_reports_load.py |
