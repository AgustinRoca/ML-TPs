import numpy as np


def fill_from_nearest(df, column, feature_columns):
    """Returns `column` with each missing value copied from the nearest row that has one.

    The distance is Euclidean over `feature_columns`, standardized (mean 0, std 1) so that no column dominates by its
    units. Don't use the class to predict, or other outcomes, as features: they would leak into the filled values.
    The feature columns must have no missing values.
    """
    features = df[feature_columns].astype(float)
    features = ((features - features.mean()) / features.std()).to_numpy()
    values = df[column].copy()
    missing = values.isna().to_numpy()
    donors = np.flatnonzero(~missing)
    for position in np.flatnonzero(missing):
        distances = np.linalg.norm(features[donors] - features[position], axis=1)
        values.iloc[position] = values.iloc[donors[np.argmin(distances)]]
    return values
