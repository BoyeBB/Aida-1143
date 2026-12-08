"""Custom, sklearn-compatible transformers for AIDA1143 Lab 2 Option E.
Keep this file beside the notebook. Each fit occurs on the training fold only.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURES = [
    "Cement", "Blast Furnace Slag", "Fly Ash", "Water",
    "Superplasticizer", "Coarse Aggregate", "Fine Aggregate", "Age",
]
EXTRA_FEATURES = [
    "water_binder_ratio", "cement_water_ratio",
    "age_cement_interaction", "slag_super_interaction", "age_bin",
]
FORMULAS = {
    "water_binder_ratio": "Water / (Cement + Blast Furnace Slag + Fly Ash + 1e-6)",
    "cement_water_ratio": "Cement / (Water + 1e-6)",
    "age_cement_interaction": "Age * Cement",
    "slag_super_interaction": "Blast Furnace Slag * Superplasticizer",
    "age_bin": "Age divided into four quantile bins, with edges learned on train only",
}

class ConcreteFeatures(BaseEstimator, TransformerMixin):
    """Add selected engineered features; age-bin edges learned in fit only."""
    def __init__(self, selected=()):
        self.selected = selected

    def fit(self, X, y=None):
        X = self._coerce(X)
        if "age_bin" in self.selected:
            age = X["Age"].dropna()
            if len(age) == 0:
                self.age_edges_ = np.array([7.0, 28.0, 90.0])
            else:
                self.age_edges_ = np.unique(np.nanquantile(age, [0.25, 0.5, 0.75]))
        self.feature_names_out_ = list(FEATURES) + [f for f in EXTRA_FEATURES if f in self.selected]
        return self

    def transform(self, X):
        X = self._coerce(X)
        result = X.loc[:, FEATURES].copy()
        if "water_binder_ratio" in self.selected:
            result["water_binder_ratio"] = X["Water"] / (
                X["Cement"] + X["Blast Furnace Slag"] + X["Fly Ash"] + 1e-6)
        if "cement_water_ratio" in self.selected:
            result["cement_water_ratio"] = X["Cement"] / (X["Water"] + 1e-6)
        if "age_cement_interaction" in self.selected:
            result["age_cement_interaction"] = X["Age"] * X["Cement"]
        if "slag_super_interaction" in self.selected:
            result["slag_super_interaction"] = X["Blast Furnace Slag"] * X["Superplasticizer"]
        if "age_bin" in self.selected:
            result["age_bin"] = np.searchsorted(self.age_edges_, X["Age"], side="right").astype(float)
            result.loc[X["Age"].isna(), "age_bin"] = np.nan
        return result.loc[:, self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)

    @staticmethod
    def _coerce(X):
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            df = pd.DataFrame(X, columns=FEATURES)
        return df.loc[:, FEATURES].apply(pd.to_numeric, errors="coerce")

class IQRClipper(BaseEstimator, TransformerMixin):
    """Learn Tukey IQR bounds on the training fold, clip numeric columns only."""
    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = self._df(X)
        self.columns_ = list(X.columns)
        q1 = X.quantile(0.25)
        q3 = X.quantile(0.75)
        spread = q3-q1
        self.lower_ = q1 - self.k*spread
        self.upper_ = q3 + self.k*spread
        return self

    def transform(self, X):
        X = self._df(X)
        return X.loc[:,self.columns_].clip(lower=self.lower_, upper=self.upper_, axis="columns")

    def count_changed(self, X):
        X = self._df(X).loc[:,self.columns_]
        changed = (X.ne(self.transform(X))) & X.notna()
        return changed.sum().astype(int).to_dict()

    @staticmethod
    def _df(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("IQRClipper expects a pandas DataFrame from ConcreteFeatures")
        return X.copy()
