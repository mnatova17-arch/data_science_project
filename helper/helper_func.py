import pandas as pd

def convert_data_types(df: pd.DataFrame, column_types: dict) -> pd.DataFrame:
    df = df.copy()
    for column, data_type in column_types.items():
        if column not in df.columns:
            continue
        if data_type == "datetime":
            df[column] = pd.to_datetime(df[column], errors="coerce")
        elif data_type == "numeric":
            df[column] = pd.to_numeric(df[column], errors="coerce")
        else:
            df[column] = df[column].astype(data_type)
    return df


def drop_unnecessary_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    df = df.copy()
    existing_columns = [col for col in columns if col in df.columns]
    return df.drop(columns=existing_columns)


def detect_outliers(df: pd.DataFrame, column: str):
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
    ]
    return outliers, lower_bound, upper_bound


def fill_columns(df: pd.DataFrame, column_fill_values: dict) -> pd.DataFrame:
    df = df.copy()
    for column, fill_value in column_fill_values.items():
        if column in df.columns and fill_value is not None:
            df[column] = df[column].fillna(fill_value)
    return df


def drop_missing_values(df: pd.DataFrame, columns: list, how: str = "any") -> pd.DataFrame:
    df = df.copy()
    existing_columns = [col for col in columns if col in df.columns]
    return df.dropna(subset=existing_columns, how=how)


def drop_duplicates(df: pd.DataFrame, columns: list | None = None, keep: str = "first") -> pd.DataFrame:
    df = df.copy()
    if columns is None:
        return df.drop_duplicates(keep=keep)
    existing_columns = [col for col in columns if col in df.columns]
    return df.drop_duplicates(subset=existing_columns, keep=keep)