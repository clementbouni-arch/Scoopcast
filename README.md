<div align="center">
<img src="assets/banner.png" alt="ScoopCast banner" width="850"/>

# ScoopCast

**Forecasting beachfront ice cream demand with classical time-series models (AR · MA · ARMA)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-0.14-0B3D45)](https://www.statsmodels.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-E0693A.svg)](LICENSE)

</div>

## Overview

ScoopCast is a small, self-contained case study in classical time-series forecasting.
It walks through the reasoning a data scientist would actually go through when asked
*"how many units should we prepare tomorrow?"* — starting from naive baselines, reading
correlograms to diagnose the right model family, and ending with a fitted **ARMA(1,1)** model
that is compared, quantitatively, against simpler alternatives.

The running example is a beachfront ice cream stand deciding how many tubs to prepare each
morning from four seasons of daily sales — no weather data, no calendar features, just the
signal already present in the series itself.

**Why it's here:** this project exists as a clear, from-scratch demonstration of AR/MA/ARMA
reasoning — autocorrelation implemented by hand and cross-checked against `statsmodels`,
model order chosen by reading an ACF/PACF rather than grid-searched blindly, and every model
validated against a proper walk-forward, one-day-ahead evaluation instead of a single static
train/test split.

## Key results

| Model                         | Mean absolute error (units/day) |
|--------------------------------|:---:|
| Always the historical average  | 30.4 |
| Same as yesterday              | 19.0 |
| MA(3), single season           | ~14  |
| MA(3), full 4-season history   | ~13  |
| **ARMA(1,1), full history**    | **~12** |

ARMA(1,1) is selected over MA(3) using two independent criteria — a lower AIC with fewer
parameters, and a Ljung-Box test confirming its residuals are indistinguishable from white
noise — not just a lower error on one split.

<div align="center">
<img src="assets/example_forecast.png" alt="7-day forecast with confidence interval" width="700"/>
</div>

## Features

- **From-scratch autocorrelation function**, validated bit-for-bit against `statsmodels.tsa.stattools.acf`.
- **ACF/PACF-driven model selection**: the notebook shows *why* MA(3) looks right on a small
  sample and *why* that conclusion reverses once more data is available — a common real-world trap.
- **Walk-forward evaluation**: every model is scored the way it would actually be used —
  refit once, then rolled forward one real observation at a time.
- **Residual diagnostics** (Ljung-Box) as a second, independent check beyond raw error.
- **7-day-ahead forecasting** with confidence intervals, showing exactly where the model's
  reliability drops off.
- A small, reusable plotting/scoring library (`src/utils.py`) kept separate from the modelling
  narrative in the notebook.

## Tech stack

| Purpose            | Library |
|---------------------|---------|
| Data handling        | [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/) |
| Time-series modelling | [statsmodels](https://www.statsmodels.org/) (ARIMA, ACF/PACF, Ljung-Box) |
| Visualization         | [Matplotlib](https://matplotlib.org/) |
| Notebook environment   | [Jupyter](https://jupyter.org/) |

## Project structure

```
scoopcast/
├── assets/
│   └── banner.png                  # project banner (PNG, generated for this project)
├── data/
│   └── beach_icecream_sales.csv    # 4 seasons of daily sales (illustrative dataset)
├── notebooks/
│   └── scoopcast_forecast.ipynb    # the full analysis, end to end
├── src/
│   └── utils.py                    # plotting & scoring helpers used by the notebook
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- pip

### Installation

```bash
git clone https://github.com/<your-username>/scoopcast.git
cd scoopcast
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Running the analysis

```bash
jupyter notebook notebooks/scoopcast_forecast.ipynb
```

Run all cells top to bottom — the notebook is fully self-contained and takes well under a
minute to execute end-to-end.

## Data

`data/beach_icecream_sales.csv` contains 488 rows: one daily sales figure per day the stand
was open, from June 1st to September 30th, across four simulated summer seasons (2022–2025).
It is a synthetic dataset built to exhibit realistic short-term autocorrelation, generated for
this project as a clean, dependency-free way to demonstrate ARMA modelling end to end.

| Column       | Description                          |
|--------------|---------------------------------------|
| `date`       | Calendar date (ISO 8601)              |
| `season`     | Summer season (2022–2025)             |
| `units_sold` | Ice cream units sold that day         |

## Roadmap

- [ ] Add `SARIMA` to capture weekly seasonality once day-of-week effects are tracked
- [ ] Add exogenous regressors (temperature, precipitation) via `SARIMAX`
- [ ] Rolling re-estimation instead of a single fixed fit per season
- [ ] Package the forecasting pipeline behind a small CLI

## License

This project is licensed under the [MIT License](LICENSE) — free to use, modify, and
distribute, with attribution.

## Author

**Clément Bouni** — Cybersecurity Cloud Engineer, background in telecommunications
engineering and self-directed machine learning study.
