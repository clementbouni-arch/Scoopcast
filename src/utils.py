"""
Plotting and scoring helpers for the ScoopCast demand-forecasting notebook.

Everything here is presentation logic (charts, tables, error metrics) so that
the notebook itself can stay focused on the modelling story.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# A small, consistent palette used across every chart in the project.
COLOR_ACTUAL = "#0B3D45"
COLOR_FORECAST = "#E0693A"
COLOR_MEAN = "#7A7A7A"


def mae(y_true, y_pred):
    """Mean Absolute Error: the average gap, in units sold, between reality and forecast.

    Arguments:
    y_true -- array of observed sales
    y_pred -- array of predicted sales, same length

    Returns:
    score -- the mean absolute error
    """
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def one_day_ahead_forecast(fitted_result, series, n_test):
    """Predict each of the last n_test days, one day ahead, without re-fitting the model.

    Every evening, the model looks at everything observed so far and predicts
    tomorrow. The coefficients are the ones learned on the training set: only
    the observation window moves forward.

    Arguments:
    fitted_result -- a fitted statsmodels ARIMA result
    series -- the complete sales series (training period + test period)
    n_test -- number of days at the end of the series to predict

    Returns:
    forecasts -- array of n_test one-day-ahead predictions
    """
    extended = fitted_result.apply(np.asarray(series, dtype=float))
    return extended.get_prediction(start=len(series) - n_test).predicted_mean


def scoreboard(scores):
    """Sort a dict of {model name: MAE} into a readable DataFrame, best model first.

    Arguments:
    scores -- dict mapping a model name to its MAE

    Returns:
    table -- DataFrame with columns "model" and "mean error (units/day)"
    """
    table = pd.DataFrame({
        "model": list(scores),
        "mean error (units/day)": list(scores.values()),
    })
    return table.sort_values("mean error (units/day)").round(2).reset_index(drop=True)


def plot_sales(df, title="Daily beachfront ice cream sales"):
    """Plot the daily sales, one color per season.

    Arguments:
    df -- DataFrame with columns date, season and units_sold
    title -- title of the figure
    """
    plt.figure(figsize=(13, 4))
    for season, group in df.groupby("season"):
        plt.plot(group["date"], group["units_sold"], linewidth=1, label=f"summer {season}")
    plt.axhline(df["units_sold"].mean(), color="black", linestyle="--", linewidth=1,
                label=f"average ({df['units_sold'].mean():.0f})")
    plt.ylabel("Units sold")
    plt.title(title)
    plt.legend(ncol=5, fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_correlograms(series, lags=15, title=""):
    """Draw the ACF and the PACF of a series side by side.

    The shaded band is the zone where a bar is indistinguishable from zero:
    only the bars sticking out of it carry real information.

    Arguments:
    series -- the time series, as an array
    lags -- number of lags to display
    title -- extra text appended to both subplot titles
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    plot_acf(np.asarray(series, dtype=float), lags=lags, ax=axes[0])
    axes[0].set_title(f"ACF {title}".strip())
    plot_pacf(np.asarray(series, dtype=float), lags=lags, ax=axes[1], method="ywm")
    axes[1].set_title(f"PACF {title}".strip())
    for ax in axes:
        ax.set_xlabel("Lag (days)")
    plt.tight_layout()
    plt.show()


def plot_forecasts(dates, actual, forecasts, title="One-day-ahead forecast"):
    """Plot the real sales of the test period against one or several models.

    Arguments:
    dates -- dates of the test period
    actual -- observed sales over that period
    forecasts -- dict mapping a model name to its array of predictions
    title -- title of the figure
    """
    plt.figure(figsize=(13, 4.5))
    plt.plot(dates, actual, color=COLOR_ACTUAL, marker="o", markersize=4, linewidth=2, label="actual sales")
    for name, values in forecasts.items():
        plt.plot(dates, values, marker=".", linewidth=1.2, alpha=0.9, label=name)
    plt.ylabel("Units sold")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_week_ahead(history, fitted_result, steps=7, days_shown=40, title="Next week at the stand"):
    """Plot the last observed days, then the forecast for the coming days with its confidence band.

    Arguments:
    history -- the observed series used to fit the model
    fitted_result -- a fitted statsmodels ARIMA result
    steps -- number of days to forecast
    days_shown -- number of past days to show before the forecast
    title -- title of the figure
    """
    history = np.asarray(history, dtype=float)
    forecast = fitted_result.get_forecast(steps=steps)
    mean = np.asarray(forecast.predicted_mean, dtype=float)
    interval = np.asarray(forecast.conf_int(), dtype=float)

    past = np.arange(-days_shown, 0)
    future = np.arange(1, steps + 1)

    plt.figure(figsize=(11, 4.5))
    plt.plot(past, history[-days_shown:], color=COLOR_ACTUAL, linewidth=1.5, label="observed sales")
    plt.plot(future, mean, color=COLOR_FORECAST, marker="o", linewidth=2, label="forecast")
    plt.fill_between(future, interval[:, 0], interval[:, 1], color=COLOR_FORECAST, alpha=0.15,
                      label="95% confidence interval")
    plt.axhline(history.mean(), color=COLOR_MEAN, linestyle="--", linewidth=1, label="historical average")
    plt.axvline(0, color=COLOR_MEAN, linewidth=0.8)
    plt.xlabel("Days (0 = today)")
    plt.ylabel("Units sold")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
