import numpy as np
import pandas as pd

def clean_data(df):

    print("Before:", df.shape)

    # remove duplicates
    df = df.drop_duplicates()

    # remove NaN
    df = df.dropna()

    # remove fully zero rows (bad MediaPipe)
    df = df.loc[~(df.iloc[:, :-1] == 0).all(axis=1)]

    # clip outliers
    for col in df.columns[:-1]:
        low = df[col].quantile(0.01)
        high = df[col].quantile(0.99)
        df[col] = np.clip(df[col], low, high)

    print("After:", df.shape)

    return df