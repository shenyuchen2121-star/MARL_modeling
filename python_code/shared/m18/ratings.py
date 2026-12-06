"""Fit a fixed regression on three conditions and predict ratings in the fourth."""

import numpy as np
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .ordinal import OrderedModel
from .settings import TARGETS


# Fit the same input specification to both ratings and predict the held-out condition.
def fit_reports(frame, features, family="pls", parameter=4):
    # Each participant contributes three training rows and one held-out condition.
    train = frame[frame.condition.ne("Indi_NegRep")]
    test = frame[frame.condition.eq("Indi_NegRep")].copy()
    assert len(train) == 126 and len(test) == test.subject.nunique() == 42
    scale = StandardScaler().fit(train[features])
    x, xt = scale.transform(train[features]), scale.transform(test[features])
    y = train[TARGETS].to_numpy()
    if family == "ordinal":
        # Convert cumulative category probabilities back to the original rating units.
        predictions = []
        for column, step in enumerate((1.0, 10.0)):
            classes = np.rint(y[:, column] / step).astype(int)
            model = OrderedModel(parameter, "logit").fit(x, classes)
            if not model.success:
                raise RuntimeError(model.message)
            predictions.append(model.predict_proba(xt) @ np.arange(11) * step)
        fitted = np.column_stack(predictions)
    else:
        if family == "ridge":
            model = Ridge(alpha=len(train) * parameter, solver="cholesky")
        elif family == "pls":
            model = PLSRegression(n_components=parameter, scale=False, max_iter=1000, tol=1e-8)
        else:
            raise ValueError(f"Unknown regression family: {family}")
        # Both reports are standardized using only the training conditions.
        scaler = StandardScaler().fit(y)
        model.fit(x, scaler.transform(y))
        fitted = scaler.inverse_transform(model.predict(xt))
    for index, target in enumerate(TARGETS):
        test["predicted_" + target] = fitted[:, index]
    return test


def metrics(frame, target):
    """Return rank association and root mean square error on the report's original scale."""
    actual, predicted = frame[target], frame["predicted_" + target]
    return float(spearmanr(actual, predicted).statistic), float(np.sqrt(np.mean((actual - predicted) ** 2)))
