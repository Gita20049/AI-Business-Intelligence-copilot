"""
forecast_utils.py
Lightweight forecasting using statsmodels Exponential Smoothing (Holt's method).
Kept dependency-light so it deploys cleanly on Streamlit Cloud (no Prophet/Stan).
"""

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def forecast_series(df: pd.DataFrame, date_col: str, value_col: str, periods: int = 12):
    """
    Returns a DataFrame with historical + forecasted values and a 'type' column
    ('actual' / 'forecast') for easy plotting.
    """
    ts = df[[date_col, value_col]].dropna().copy()
    ts[date_col] = pd.to_datetime(ts[date_col])
    ts = ts.sort_values(date_col)
    ts = ts.groupby(date_col, as_index=False)[value_col].sum()

    series = ts.set_index(date_col)[value_col]
    if len(series) < 6:
        raise ValueError("Need at least 6 data points to forecast reliably.")

    model = ExponentialSmoothing(
        series, trend="add", seasonal=None, initialization_method="estimated"
    ).fit()

    forecast_values = model.forecast(periods)

    # infer frequency for future dates; default to daily if unknown
    freq = pd.infer_freq(series.index) or "D"
    future_index = pd.date_range(
        start=series.index[-1], periods=periods + 1, freq=freq
    )[1:]

    hist_df = pd.DataFrame(
        {date_col: series.index, value_col: series.values, "type": "actual"}
    )
    fut_df = pd.DataFrame(
        {date_col: future_index, value_col: forecast_values.values, "type": "forecast"}
    )
    return pd.concat([hist_df, fut_df], ignore_index=True)