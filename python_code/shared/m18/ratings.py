"""Fit a fixed regression on three conditions and predict ratings in the fourth."""

import numpy as np
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from .settings import TARGETS


# Fit the same input specification to both ratings and predict the held-out condition.
def fit_reports(frame, features, predict=None):
    # Each participant contributes three training rows and one held-out condition.
    train = frame[frame.condition.ne("Indi_NegRep")]
    test = frame[frame.condition.eq("Indi_NegRep")].copy()
    assert len(train) == 126 and len(test) == test.subject.nunique() == 42
    scale = StandardScaler().fit(train[features])
    x, xt = scale.transform(train[features]), scale.transform(test[features])
    y = train[TARGETS].to_numpy()
    if predict is None:
        model = PLSRegression(n_components=4, scale=False, max_iter=1000, tol=1e-8)
        scaler = StandardScaler().fit(y)
        model.fit(x, scaler.transform(y))
        fitted = scaler.inverse_transform(model.predict(xt))
    else:
        fitted = predict(x, y, xt)
    for index, target in enumerate(TARGETS):
        test["predicted_" + target] = fitted[:, index]
    return test


def metrics(frame, target):
    """Return rank association and root mean square error on the report's original scale."""
    actual, predicted = frame[target], frame["predicted_" + target]
    return float(spearmanr(actual, predicted).statistic), float(np.sqrt(np.mean((actual - predicted) ** 2)))
