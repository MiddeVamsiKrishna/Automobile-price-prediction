import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin

def clean_data(df):
    df = df.copy()

    # brand from name, fixing misspellings
    df["brand"] = df["name"].str.split().str[0].str.lower()
    df["brand"] = df["brand"].replace({
        "maxda": "mazda", "porcshce": "porsche", "toyouta": "toyota",
        "vokswagen": "volkswagen", "vw": "volkswagen"})

    # number words to numbers
    words = {"two": 2, "three": 3, "four": 4, "five": 5,
             "six": 6, "eight": 8, "twelve": 12}
    for col in ["doornumbers", "cylindernumber"]:
        df[col] = df[col].map(words)

    return df.drop(columns=["ID", "name"])

class IQRClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Caps outliers using limits learned from training data."""
    def fit(self, X, y=None):
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.low_ = q1 - 1.5 * (q3 - q1)
        self.high_ = q3 + 1.5 * (q3 - q1)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)