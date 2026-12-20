import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np


def parse() -> None:
    text_df = pd.read_csv('emails.csv')

    text_df = text_df.drop_duplicates()

    text_df = text_df.dropna()

    text_df = text_df.sample(
        frac=1,
        random_state=42
    )

    train_df, temp_df = train_test_split(text_df, test_size=0.2, random_state=42)
    valid_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    X_train = train_df['text'].to_numpy(dtype=object)
    y_train = train_df['spam'].to_numpy(dtype=np.int32)
    X_valid = valid_df['text'].to_numpy(dtype=object)
    y_valid = valid_df['spam'].to_numpy(dtype=np.int32)
    X_test = test_df['text'].to_numpy(dtype=object)
    y_test = test_df['spam'].to_numpy(dtype=np.int32)

    np.savez(
        'numpy_arrays.npz',
        X_train=X_train,
        y_train=y_train,
        X_valid=X_valid,
        y_valid=y_valid,
        X_test=X_test,
        y_test=y_test
    )


if __name__ == '__main__':
    parse()
