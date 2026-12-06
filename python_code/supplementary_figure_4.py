"""Render nine fixed regression specifications on the six published neural indices."""


import pandas as pd
from threadpoolctl import threadpool_limits
from shared.m18.publication import rating_grid, read_options, plot_predictions, save_rating_grid
from shared.m18.ratings import fit_reports
import numpy as np
from functools import partial
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr, log_ndtr, log_expit
from shared.m18.settings import DATA, REPORT_FEATURES

FIGURE_NAME = "Supplementary Figure 4"

# Three alternative settings for each regression family.
REGRESSION_ROWS = [("ridge", (0.025, 0.1, 1)), ("pls", (2, 3, 5)), ("ordinal", (0.025, 0.1, 1))]


# Ordered thresholds map a standardized predictor to eleven report categories.
class OrderedModel:
    """Exact categorical cumulative-link likelihood with ordered cutpoints."""

    def __init__(self, alpha=0.1, link="logit"):
        self.alpha = alpha
        self.link = link

    def cdf_pdf(self, z):
        if self.link == "logit":
            c = expit(z)
            return c, c * (1 - c)
        return ndtr(z), np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

    def log_interval(self, lower, upper):
        """Stable log[F(upper)-F(lower)], switching to survival in the right tail."""
        if self.link == "logit":
            lc_lo = log_expit(lower)
            lc_hi = log_expit(upper)
            ls_lo = log_expit(-lower)
            ls_hi = log_expit(-upper)
        else:
            lc_lo = log_ndtr(lower)
            lc_hi = log_ndtr(upper)
            ls_lo = log_ndtr(-lower)
            ls_hi = log_ndtr(-upper)
        right = lower > 0
        a = np.where(right, ls_lo, lc_hi)
        b = np.where(right, ls_hi, lc_lo)
        return a + np.log(-np.expm1(np.minimum(b - a, -1e-15)))

    def log_pdf(self, z):
        if self.link == "logit":
            return log_expit(z) + log_expit(-z)
        return -0.5 * z * z - 0.5 * np.log(2 * np.pi)

    def unpack(self, v, p):
        raw = v[p:]
        theta = np.r_[raw[0], raw[0] + np.cumsum(np.logaddexp(0, raw[1:]) + 1e-5)]
        return v[:p], theta

    # Evaluate the penalized negative log-likelihood and its analytic gradient.
    def objective(self, v, x, y):
        n, p = x.shape
        b, theta = self.unpack(v, p)
        z = theta[None, :] - x @ b[:, None]
        ze = np.c_[np.full(n, -np.inf), z, np.full(n, np.inf)]
        idx = np.arange(n)
        lower = ze[idx, y]
        upper = ze[idx, y + 1]
        lp = self.log_interval(lower, upper)
        hi = np.exp(self.log_pdf(upper) - lp)
        lo = np.exp(self.log_pdf(lower) - lp)
        loss = -lp.mean() + 0.5 * self.alpha * (b @ b)
        gb = x.T @ (hi - lo) / n + self.alpha * b
        gt = np.bincount(y + 1, weights=-hi, minlength=12) + np.bincount(y, weights=lo, minlength=12)
        gt = gt[1:11] / n
        gr = np.r_[gt.sum(), np.cumsum(gt[::-1])[::-1][1:] * expit(v[p + 1 :])]
        return loss, np.r_[gb, gr]

    # Optimize ordered cut points and slopes on the training conditions.
    def fit(self, x, y):
        counts = np.bincount(y, minlength=11) + 0.5
        theta = logit(np.cumsum(counts)[:-1] / counts.sum())
        raw = np.r_[theta[0], np.log(np.expm1(np.diff(theta)))]
        init = np.r_[np.zeros(x.shape[1]), raw]
        fit = minimize(
            self.objective,
            init,
            args=(x, y),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-6, "maxls": 40},
        )
        self.b, self.theta = self.unpack(fit.x, x.shape[1])
        self.success = bool(fit.success)
        self.message = str(fit.message)
        self.iterations = int(fit.nit)
        return self

    # Recover one probability for each original report category.
    def predict_proba(self, x):
        z = self.theta[None, :] - x @ self.b[:, None]
        ze = np.c_[np.full(len(x), -np.inf), z, np.full(len(x), np.inf)]
        return np.exp(self.log_interval(ze[:, :-1], ze[:, 1:]))


def predict_comparison(x, y, xt, family, parameter):
    """Return the two predictions under the specified Figure 4 regression."""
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
            model = Ridge(alpha=len(x) * parameter, solver="cholesky")
        elif family == "pls":
            model = PLSRegression(n_components=parameter, scale=False, max_iter=1000, tol=1e-8)
        else:
            raise ValueError(f"Unknown regression family: {family}")
        # Both reports are standardized using only the training conditions.
        scaler = StandardScaler().fit(y)
        model.fit(x, scaler.transform(y))
        fitted = scaler.inverse_transform(model.predict(xt))
    return fitted


def main():
    """Build this figure from the fixed settings and write its numerical tables."""
    args = read_options(__doc__)
    audit = args.output / (FIGURE_NAME.replace(" ", "_") + "_tables")
    audit.mkdir(parents=True, exist_ok=True)
    headings = [
        (f"PLS regression ({value} components)" if family == "pls"
         else f"{family.capitalize()} regression (λ = {value:g})")
        for family, values in REGRESSION_ROWS for value in values
    ]
    fig, axes = rating_grid(headings)
    with threadpool_limits(1):
        # Load the fitted M18 indices, or reproduce them from the participant trajectories.
        if args.retrain:
            from shared.m18.training import train

            frame, trace = train(args.output / "M18_fits" / "gru")
        else:
            frame = pd.read_csv(DATA / "gru.csv")

        # Each panel pair uses the same six indices and a single regression setting.
        jobs = []
        for family, parameters in REGRESSION_ROWS:
            for value in parameters:
                predict = partial(predict_comparison, family=family, parameter=value)
                jobs.append((f"{family}_{value}", fit_reports(frame, REPORT_FEATURES, predict)))
        plot_predictions(axes, jobs, audit, 1.5)

    save_rating_grid(fig, axes, args.output, FIGURE_NAME)


if __name__ == "__main__":
    main()
