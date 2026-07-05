"""
data_utils.py
Loading, profiling, and lightweight chart-suggestion helpers for tabular data.
"""

import pandas as pd


def load_tabular_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Upload a .csv or .xlsx file.")


def build_schema_string(df: pd.DataFrame) -> str:
    lines = [f"- {col}: {str(dtype)}" for col, dtype in df.dtypes.items()]
    return "\n".join(lines)


def build_profile_string(df: pd.DataFrame, max_cols: int = 25) -> str:
    parts = [f"Rows: {len(df)}, Columns: {len(df.columns)}"]
    parts.append("\nColumn summary:")
    for col in df.columns[:max_cols]:
        s = df[col]
        missing = s.isna().sum()
        if pd.api.types.is_numeric_dtype(s):
            parts.append(
                f"- {col} (numeric): mean={s.mean():.2f}, min={s.min():.2f}, "
                f"max={s.max():.2f}, missing={missing}"
            )
        else:
            top = s.value_counts().head(3).to_dict()
            parts.append(f"- {col} (categorical): top_values={top}, missing={missing}")
    return "\n".join(parts)


def suggest_chart_columns(df: pd.DataFrame):
    """Return (numeric_cols, categorical_cols, datetime_cols) for auto-charting."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    datetime_cols = df.select_dtypes(include="datetime").columns.tolist()

    # try to detect date-like string columns
    for col in df.select_dtypes(include="object").columns:
        try:
            pd.to_datetime(df[col], errors="raise")
            datetime_cols.append(col)
        except Exception:
            pass

    categorical_cols = [
        c for c in df.select_dtypes(include="object").columns if c not in datetime_cols
    ]
    return numeric_cols, categorical_cols, datetime_cols