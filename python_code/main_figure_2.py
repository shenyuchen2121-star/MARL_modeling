"""Train K08, K05 and T06 group models and render the twelve panels of Main Figure 2."""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from shared.clinical.study import ClinicalStudy, options
from shared.clinical.forecast import batch, forecast, split_records
from shared.marl.engine import readout
from shared.clinical.style import FONT_RC, save_layered_png, stars, style


# Dimensions in points; axes and text anchors in normalized figure coordinates.
SIZE = (24.06827799479167, 15.740243748947597)
BOXES = {
    1: (0.04793983198704323, 0.7123735383355825, 0.20566490054133374, 0.22871841563958228),
    2: (0.2897905898881154, 0.7123735383355825, 0.20566490054133368, 0.22871841563958228),
    3: (0.5316413477891876, 0.7123735383355825, 0.20566490054133368, 0.22871841563958228),
    5: (0.04948480309449515, 0.3808734660098921, 0.20566490054133368, 0.22871841563958223),
    6: (0.297615122180483, 0.3808734660098921, 0.20566490054133368, 0.22871841563958223),
    7: (0.53872605671663, 0.3808734660098921, 0.20566490054133368, 0.22871841563958223),
    8: (0.7798369912527768, 0.3808734660098921, 0.20566490054133368, 0.22871841563958223),
    9: (0.042049933951195426, 0.049514126280209264, 0.20566490054133368, 0.2287184155805602),
    10: (0.29059573773884106, 0.049514126280209264, 0.20566490054133368, 0.2287184155805602),
    11: (0.5391415415264866, 0.049514126280209264, 0.20566490054133368, 0.2287184155805602),
    12: (0.7876873453141323, 0.049514126280209264, 0.20566490054133368, 0.2287184155805602),
    13: (0.7734877540566221, 0.747316629613852, 0.08932919922502369, 0.13659254801208198),
    14: (0.8898234553729321, 0.747316629613852, 0.08932919922502369, 0.13659254801208198),
}
LABELS = {
    "a": (0.022491397324100423, 0.9707121267471024),
    "b": (0.26434215522517257, 0.9707121267471024),
    "c": (0.5061929131262448, 0.9707121267471024),
    "d": (0.7480393193936791, 0.9707121267471024),
    "e": (0.02403636843155234, 0.6392120544214119),
    "f": (0.2721666875175402, 0.6392120544214119),
    "g": (0.5132776220536872, 0.6392120544214119),
    "h": (0.754388556589834, 0.6392120544214119),
    "i": (0.016601499234153053, 0.3078527149398989),
    "j": (0.2651473029676991, 0.3078527149398989),
    "k": (0.5136931067012454, 0.3078527149398989),
    "l": (0.7622389104347912, 0.3078527149398989),
}
# Shared duration scale for panels g and h.
REPAIR_LIMITS = (-1.5379073633861713, 3.548324932154968)


COLORS = {"BPD": "#CC6677", "HC": "#4477AA"}


# Prepare the comparison cohorts and the fixed K08 event models.
def full_partner_conditions(study):
    datasets = ("K05", "T06")
    groups = [[r for r in study.records(ds) if r["group"] == "HC"] for ds in datasets]
    return study.paired_models([f"full/{ds}/HC" for ds in datasets], groups, "both")

def event_models(study):
    train, test = split_records(study.records("K08"), 323, 1 / 3)
    groups = [[r for r in train if r["group"] == g] for g in ("BPD", "HC")]
    return study.paired_models(
        ["event323/BPD", "event323/HC"],
        groups,
        "trustee",
        lanes=160,
        positions=(124, 125),
        continuation=True,
    ), test


# Forecast the occurrence of coaxing and repair.
def event_matrices(models, test):
    outcomes = {"coax": [], "repair": []}
    for group, model in zip(("BPD", "HC"), models):
        rows = [r for r in test if r["group"] == group]
        invest = np.array([r["investments"] for r in rows])
        repay = np.array([r["returns"] for r in rows])
        ip = forecast(model, rows, 5, "investor")["mean"][:, 0, :].copy()
        rp = forecast(model, rows, 5, "trustee")["mean"][:, 0, :]
        ip[:, :5] = invest[:, :5]
        actual = (invest > 0) & (invest <= 5) & (repay >= invest)
        coax = (invest > 0) & (invest <= 5) & (3 * invest * rp >= invest)
        prior = (ip > 0) & (ip <= 5) & (repay >= ip)
        outcomes["coax"].extend(zip(actual[:, 5:].any(1), coax[:, 5:].any(1)))
        outcomes["repair"].extend(
            zip((actual[:, 4:9] & (invest[:, 5:] > 5)).any(1), (prior[:, 4:9] & (ip[:, 5:] > 5)).any(1))
        )
    matrices = []
    for task, rows in outcomes.items():
        actual, pred = np.asarray(rows).T
        matrices.append(
            dict(
                task=task,
                TN=sum(~actual & ~pred),
                FP=sum(~actual & pred),
                FN=sum(actual & ~pred),
                TP=sum(actual & pred),
                accuracy=(actual == pred).mean(),
            )
        )
    return pd.DataFrame(matrices)


# Format a two-sided probability for figure annotations.
def pformat(p):
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


# Plot the fitted line and its inner and outer intervals.
def plot_bands(ax, b, color, cluster=False):
    ax.fill_between(b.x, b.pi_low, b.pi_high, color="#F3B75A", alpha=0.20, lw=0, zorder=0)
    ax.plot(b.x, b.pi_low, color="#D9913A", ls="--", lw=0.7, alpha=0.7)
    ax.plot(b.x, b.pi_high, color="#D9913A", ls="--", lw=0.7, alpha=0.7)
    ax.fill_between(
        b.x,
        b.ci_low,
        b.ci_high,
        color="#66B7D1" if cluster else color,
        alpha=0.32 if cluster else 0.20,
        lw=0,
        zorder=1,
    )
    ax.plot(b.x, b["fit"], color="#2A9BAC" if cluster else color, lw=1.5, zorder=2)


# Place the panel letter at its publication coordinates.
def add_label(fig, groups, key, x, y, size=32):
    text = fig.text(x, y, key, fontsize=size, fontweight="bold", ha="left", va="bottom")
    groups[key]["texts"].append(text)


# Estimate the slope and cluster its sampling uncertainty by interaction.
def cluster_fit(x, y, ids):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ids = np.asarray(ids)
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    groups = np.unique(ids)
    n, k = X.shape
    G = len(groups)
    if G < 2 or n <= 2 or np.linalg.matrix_rank(X) < 2:
        return beta, float("nan"), res, G, np.full((2, 2), np.nan)
    bread = np.linalg.inv(X.T @ X)
    scores = np.array([X[ids == g].T @ res[ids == g] for g in groups])
    cov = bread @ scores.T @ scores @ bread * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(max(0, cov[1, 1]))
    p = 2 * stats.t.sf(abs(beta[1] / se), G - 1) if se > 0 else float(beta[1] == 0)
    return beta, float(p), res, G, cov


# Bootstrap whole interactions for mean and prediction intervals.
def clustered_bands(x, y, ids, repeats=2000, limits=None):
    x, y, ids = np.asarray(x), np.asarray(y), np.asarray(ids)
    beta, _, residuals, _, _ = cluster_fit(x, y, ids)
    adjusted = (residuals - residuals.mean()) * np.sqrt(len(y) / (len(y) - 2))
    grid = np.linspace(x.min(), x.max(), 160)
    if limits:
        axis_grid = np.linspace(*limits, 160)
        extensions = axis_grid[(axis_grid < x.min()) | (axis_grid > x.max())]
        grid = np.unique(np.r_[grid, extensions])
    design = np.column_stack((np.ones_like(grid), grid))
    groups = np.unique(ids)
    rows = {group: np.flatnonzero(ids == group) for group in groups}
    rng = np.random.default_rng(20261010)
    curves = []
    for _ in range(3 * repeats):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        ix = np.concatenate([rows[group] for group in sampled])
        X = np.column_stack((np.ones(len(ix)), x[ix]))
        if np.linalg.matrix_rank(X) == 2:
            curves.append(design @ np.linalg.lstsq(X, y[ix], rcond=None)[0])
        if len(curves) == repeats:
            break
    assert len(curves) == repeats
    curves = np.asarray(curves)
    ci = np.quantile(curves, [0.025, 0.975], axis=0)
    pi = np.array([np.quantile(means[:, None] + adjusted, [0.025, 0.975]) for means in curves.T]).T
    return pd.DataFrame(
        dict(x=grid, fit=design @ beta, ci_low=ci[0], ci_high=ci[1], pi_low=pi[0], pi_high=pi[1])
    )


# Derive rupture, coax, consecutive repair and repayment changes from observations.
def build_events(cohorts):
    allround = []
    rupture = []
    coax = []
    repair = []
    responses = []
    for group in ["BPD", "HC"]:
        rr, o = cohorts["K08", group]
        for j, r in enumerate(rr):
            I = np.array(r["investments"], float)
            T = np.array(r["returns"], float)
            for t in range(10):
                row = dict(
                    record=r["id"],
                    group=group,
                    round=t + 1,
                    I=I[t],
                    T=T[t],
                    eip=o["eip"][j, t],
                    erp=o["erp"][j, t],
                )
                allround.append(row)
                if t > 0 and (I[t] > 5 or (I[t - 1] > 5 and I[t] <= 5)):
                    rupture.append(
                        dict(
                            record=r["id"],
                            group=group,
                            source_round=t,
                            target_round=t + 1,
                            I_previous=I[t - 1],
                            I_current=I[t],
                            event=bool(I[t - 1] > 5 and I[t] <= 5),
                            erp=o["erp"][j, t - 1],
                        )
                    )
                if 0 < I[t] <= 5:
                    event = bool(T[t] >= I[t])
                    coax.append(dict(**row, event=event))
                    if event and t <= 7:
                        duration = 0
                        for val in I[t + 1 : t + 3]:
                            if val <= 5:
                                break
                            duration += 1
                        repair.append(dict(**row, duration=duration))
    for dataset, condition in [("K05", "IMPERS"), ("T06", "PERS")]:
        rr, o = cohorts[dataset, "HC"]
        for j, r in enumerate(rr):
            I = np.array(r["investments"], float)
            T = np.array(r["returns"], float)
            rp = np.divide(T, 3 * I, out=np.zeros_like(T), where=I > 0)
            for t in range(1, 9):
                if I[t] <= 0 or I[t - 1] <= 0:
                    continue
                change = rp[t] - rp[t - 1]
                if change == 0:
                    continue
                responses.append(
                    dict(
                        record=r["id"],
                        condition=condition,
                        round=t + 1,
                        RP=change,
                        delta_eip=o["eip"][j, t + 1] - o["eip"][j, t],
                        direction="Increase" if change > 0 else "Decrease",
                        previous_rp=rp[t - 1],
                        current_rp=rp[t],
                        eip_current=o["eip"][j, t],
                        eip_next=o["eip"][j, t + 1],
                    )
                )
    result = {
        k: pd.DataFrame(v)
        for k, v in [
            ("all_rounds", allround),
            ("rupture", rupture),
            ("coax", coax),
            ("repair", repair),
            ("responses", responses),
        ]
    }
    assert len(result["all_rounds"]) == 930
    assert result["rupture"].event.sum() == 140
    assert result["repair"].group.value_counts().to_dict() == {"BPD": 37, "HC": 35}
    return result


# Use average ranks for ties in the group and association tests.
def fig2_tables(cohorts, out):
    tables = out / "tables"
    tables.mkdir(exist_ok=True, parents=True)
    events = build_events(cohorts)
    for name, d in events.items():
        d.to_csv(tables / f"{name}_events.csv", index=False)
    events["responses"] = events["responses"].loc[events["responses"].RP.abs() <= 0.6].copy()
    summaries = []
    contrasts = []
    for task in ["rupture", "coax"]:
        d = events[task].copy()
        d["bar"] = [(["BPD", "HC"].index(g)) * 2 + (0 if e else 1) for g, e in zip(d.group, d.event)]
        for bar, q in d.groupby("bar"):
            ids = q.record.to_numpy()
            y = q.erp.to_numpy()
            ug = np.unique(ids)
            score = np.array([(y[ids == g] - y.mean()).sum() for g in ug])
            sem = np.sqrt((score @ score) / len(y) ** 2 * len(ug) / (len(ug) - 1))
            summaries.append(
                dict(
                    task=task,
                    bar=bar,
                    group=q.group.iloc[0],
                    event=bool(q.event.iloc[0]),
                    mean=float(y.mean()),
                    sem=float(sem),
                    n_events=len(y),
                    n_records=len(ug),
                )
            )
        for left, right in [(0, 1), (2, 3), (0, 2), (1, 3)]:
            q = d[d.bar.isin([left, right])]
            beta, p, res, G, cov = cluster_fit(
                q.bar.eq(left).astype(float), stats.rankdata(q.erp), q.record
            )
            contrasts.append(
                dict(
                    task=task,
                    left=left,
                    right=right,
                    difference=beta[1],
                    p=p,
                    stars=stars(p),
                    n_events=len(q),
                    n_records=G,
                )
            )
        d.to_csv(tables / f"{task}_bar_points.csv", index=False)
    summary = pd.DataFrame(summaries)
    tests = pd.DataFrame(contrasts)
    summary.to_csv(tables / "event_bar_summary.csv", index=False)
    tests.to_csv(tables / "event_bar_tests.csv", index=False)
    corr = []
    bands = {}
    for letter, group in [("g", "BPD"), ("h", "HC")]:
        q = events["repair"][events["repair"].group.eq(group)]
        beta, p, res, G, cov = cluster_fit(stats.rankdata(q.eip), stats.rankdata(q.duration), q.record)
        r = stats.spearmanr(q.eip, q.duration).statistic
        corr.append(
            dict(
                panel=letter,
                group=group,
                r=r,
                p=p,
                p_method="two-sided rank slope CR1 by interaction; G-1 df",
                n_events=len(q),
                n_records=G,
                slope=beta[1],
                intercept=beta[0],
            )
        )
        bands[letter] = clustered_bands(q.eip.to_numpy(), q.duration.to_numpy(), q.record.to_numpy())
        bands[letter].to_csv(tables / f"{letter}_bands.csv", index=False)
    for letter, condition, direction, color in [
        ("i", "IMPERS", "Increase", "#4477AA"),
        ("j", "PERS", "Increase", "#CC6677"),
        ("k", "IMPERS", "Decrease", "#EE9933"),
        ("l", "PERS", "Decrease", "#228833"),
    ]:
        q = events["responses"][
            events["responses"].condition.eq(condition) & events["responses"].direction.eq(direction)
        ]
        s = stats.spearmanr(q.RP, q.delta_eip)
        b, cp, res, G, cov = cluster_fit(stats.rankdata(q.RP), stats.rankdata(q.delta_eip), q.record)
        corr.append(
            dict(
                panel=letter,
                group=condition,
                direction=direction,
                r=s.statistic,
                p=cp,
                p_method="two-sided rank-slope CR1 by interaction; G-1 df",
                n_events=len(q),
                n_records=q.record.nunique(),
                cluster_rank_p=cp,
                iid_spearman_p_sensitivity=s.pvalue,
            )
        )
        bands[letter] = clustered_bands(
            q.RP.to_numpy(),
            q.delta_eip.to_numpy(),
            q.record.to_numpy(),
            limits=(0.0, 0.6) if direction == "Increase" else (-0.6, 0.0),
        )
        bands[letter].to_csv(tables / f"{letter}_bands.csv", index=False)
    correlations = pd.DataFrame(corr)
    correlations.to_csv(tables / "correlations.csv", index=False)
    return events, summary, tests, correlations, bands


# Draw the fixed examples and forecasts, followed by the event comparisons.
def draw_fig2(cohorts, cms, out, dpi=210):
    out.mkdir(exist_ok=True, parents=True)
    events, summ, tests, corr, bands = fig2_tables(cohorts, out)
    plt.rcParams.update(FONT_RC)
    plt.rcParams.update(
        {
            "font.size": 19.5,
            "axes.labelsize": 19.5,
            "axes.titlesize": 20,
            "legend.fontsize": 15,
            "svg.fonttype": "none",
        }
    )
    W = 24.5
    H = W * 3905885 / 5943600
    fig = plt.figure(figsize=(W, H))
    groups = {}

    def axis(key, box):
        ax = fig.add_axes(box)
        style(ax)
        groups.setdefault(key, {"axes": [], "texts": []})["axes"].append(ax)
        return ax

    fig.set_size_inches(*SIZE)
    axes = {
        letter: axis(letter, BOXES.get(index, (0.77, 0.71, 0.20, 0.23)))
        for index, letter in enumerate("abcdefghijkl", 1)
    }
    for letter, (x, y) in LABELS.items():
        fig.text(x, y, letter, fontsize=32, fontweight="bold", va="baseline")
    examples = []
    for tag, rowid, title in [
        ("a", "sheet1_43", "Rupture + no coax"),
        ("b", "sheet1_53", "Coax + no repair"),
        ("c", "sheet1_34", "Coax + repair"),
    ]:
        q = events["all_rounds"][events["all_rounds"].record.eq(rowid)].sort_values("round")
        assert len(q) == 10
        a = axes[tag]
        t = q["round"]
        I = q.I.to_numpy()
        T = q["T"].to_numpy()
        a.plot(t, I, "o-", c="#4477AA", lw=1.7, ms=4, label="Investor investment")
        a.plot(t, T, "s-", c="#EE9933", lw=1.7, ms=4, label="Trustee repayment")
        a.axhline(5, color="#999999", ls="--", lw=0.8)
        a.set(
            xlim=(0.6, 10.4),
            ylim=(-0.7, 22.5),
            xticks=range(1, 11),
            yticks=[0, 5, 10, 15, 20],
            xlabel="Round",
            ylabel="Amount",
            title=title,
        )

        def arrow(label, xy, xytext, color):
            a.annotate(
                label,
                xy=xy,
                xytext=xytext,
                fontsize=15.5,
                ha="center",
                va="center",
                color=color,
                arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
            )

        if tag == "a":
            arrow("Rupture", (5, I[4]), (6.1, 12), "#4477AA")
            arrow("No coax", (5, T[4]), (8, 8.4), "#EE9933")
            a.legend(frameon=False, loc="upper right", fontsize=14)
        elif tag == "b":
            arrow("Rupture", (3, I[2]), (2.4, 17), "#4477AA")
            arrow("Coax", (4, T[3]), (5.3, 13.5), "#EE9933")
            arrow("No repair", (5, I[4]), (8, 17), "#4477AA")
            ix = np.flatnonzero((I > 0) & (I <= 5) & (T >= I))
            a.scatter(t.iloc[ix], T[ix], s=65, marker="D", fc="none", ec="#EE9933", lw=1.1)
        else:
            arrow("Rupture", (3, I[2]), (1.8, 2.2), "#4477AA")
            arrow("Coax", (3, T[2]), (5.2, 3.4), "#EE9933")
            arrow("Repair", (4, I[3]), (5, 21), "#4477AA")
        examples.append(q.assign(panel=tag))
    pd.concat(examples).to_csv(out / "tables/illustrative_observed_exchanges.csv", index=False)
    axes["d"].axis("off")
    for dx, task in [(0, "coax"), (2.8, "repair")]:
        a = axis("d", BOXES[13 if task == "coax" else 14])
        r = cms[cms.task.eq(task)].iloc[0]
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]], int)
        pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
        a.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="equal")
        for i in range(2):
            for j in range(2):
                a.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=19,
                    color="white" if pct[i, j] >= 55 else "#203040",
                )
        a.set(
            xticks=[0, 1],
            xticklabels=["No", "Yes"],
            yticks=[0, 1],
            yticklabels=["No", "Yes"],
            xlabel="Predicted",
            ylabel="Observed" if task == "coax" else "",
        )
        a.set_title(task.capitalize() + f"\nAccuracy = {r.accuracy:.1%}", fontsize=17, pad=14)
        a.tick_params(length=0, labelsize=15)
        a.set_xticks([0.5], minor=True)
        a.set_yticks([0.5], minor=True)
        a.grid(which="minor", color="white", lw=1.6)
        a.tick_params(which="minor", length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
    barcols = ["#C96A7B", "#DFA04B", "#4C83B1", "#56A58A"]
    rng = np.random.default_rng(20261009)
    point_display = []
    for tag, task in [("e", "rupture"), ("f", "coax")]:
        a = axes[tag]
        d = pd.read_csv(out / f"tables/{task}_bar_points.csv")
        for j in range(4):
            q = d[d.bar.eq(j)]
            r = summ[summ.task.eq(task) & summ.bar.eq(j)].iloc[0]
            a.bar(j, r["mean"], width=0.62, color=barcols[j], alpha=0.45, zorder=2)
            # Categorical horizontal offsets match original style; all ERP values stay exact.
            offset = rng.uniform(-0.20, 0.20, len(q))
            a.scatter(j + offset, q.erp, s=20, c=barcols[j], alpha=0.60, ec="none", zorder=3)
            point_display.extend(
                dict(task=task, record=row.record, category=j, x_display=j + off, erp=row.erp)
                for row, off in zip(q.itertuples(), offset)
            )
        top = max(0.72, float(d.erp.max()) + 0.04)
        rise = 0.10
        for (l, r), y in [((0, 1), top), ((2, 3), top), ((0, 2), top + rise), ((1, 3), top + 2 * rise)]:
            stat = tests[tests.task.eq(task) & tests.left.eq(l) & tests.right.eq(r)].iloc[0]
            a.plot([l, l, r, r], [y - 0.018, y, y, y - 0.018], c=".25", lw=0.9)
            a.text((l + r) / 2, y + 0.008, stat.stars, ha="center", va="bottom", fontsize=18)
        label = task.capitalize()
        a.set(
            xticks=range(4),
            xticklabels=[f"{label}\nBPD", f"No {task}\nBPD", f"{label}\nHC", f"No {task}\nHC"],
            ylabel="ERP",
            title=f"{label} vs No {label}",
            ylim=(0, top + 2 * rise + 0.12),
            xlim=(-0.55, 3.55),
        )
        a.tick_params(axis="x", labelsize=15, length=0, pad=7)
        a.yaxis.set_major_locator(MaxNLocator(6))
    pd.DataFrame(point_display).to_csv(out / "tables/categorical_display_offsets.csv", index=False)
    all_lo = min(bands[k].pi_low.min() for k in ["g", "h"])
    all_hi = max(bands[k].pi_high.max() for k in ["g", "h"])
    for tag, group in [("g", "BPD"), ("h", "HC")]:
        a = axes[tag]
        q = events["repair"][events["repair"].group.eq(group)]
        r = corr[corr.panel.eq(tag)].iloc[0]
        plot_bands(a, bands[tag], COLORS[group], True)
        pts = q.groupby(["eip", "duration"]).size().reset_index(name="count")
        a.scatter(
            pts.eip,
            pts.duration,
            s=23 * pts["count"],
            color=COLORS[group],
            alpha=0.8,
            ec="white",
            lw=0.35,
            zorder=4,
        )
        a.set(xlabel="EIP", ylabel="Repair duration (next 2 rounds)", ylim=REPAIR_LIMITS)
        a.set_title(f"{group}\nr = {r.r:.3f}; p = {r.p:.3f}", fontsize=19.5, pad=13)
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    for tag, condition, direction, color in [
        ("i", "IMPERS", "Increase", "#4477AA"),
        ("j", "PERS", "Increase", "#CC6677"),
        ("k", "IMPERS", "Decrease", "#EE9933"),
        ("l", "PERS", "Decrease", "#228833"),
    ]:
        a = axes[tag]
        q = events["responses"][
            events["responses"].condition.eq(condition) & events["responses"].direction.eq(direction)
        ]
        r = corr[corr.panel.eq(tag)].iloc[0]
        plot_bands(a, bands[tag], color)
        a.axhline(0, c="#aaaaaa", ls=":", lw=0.7)
        a.scatter(q.RP, q.delta_eip, s=22, c=color, alpha=0.55, ec="none", zorder=3)
        a.set(
            xlabel="ΔRP",
            ylabel="ΔEIP",
            xlim=(0, 0.6) if direction == "Increase" else (-0.6, 0),
            ylim=(-1.05, 1.05),
            xticks=[0, 0.2, 0.4, 0.6] if direction == "Increase" else [-0.6, -0.4, -0.2, 0],
            yticks=[-1, -0.5, 0, 0.5, 1],
        )
        a.set_title(
            f"{condition} {direction.lower()}\nr = {r.r:.3f}; p = {pformat(r.p)}", fontsize=19.5, pad=13
        )
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"Main Figure 2.{ext}", dpi=dpi)
    # The final repayment panels were printed as a transparent layer over the
    # graph area, x ticks and statistics. Rebuild these regions from this figure.
    lower = [axes[key] for key in "ijkl"]
    width, height = fig.get_size_inches() * 72
    sx, sy = int(width * dpi / 72) / width, int(height * dpi / 72) / height
    crops = []
    for ax in lower:
        x0, y0, ww, hh = ax.get_position().bounds
        x, y, ww, hh = x0 * width, (1 - y0 - hh) * height, ww * width, hh * height
        for left, top, right, bottom in (
            (x - 0.8, y - 0.7, x + ww + 0.8, y + hh + 1),
            (x - 19, y + hh + 1, x + ww + 19, y + hh + 26),
            (x + 20, y - 29, x + ww - 20, y - 8),
        ):
            crops.append((int(left*sx), int(top*sy), int(np.ceil(right*sx)), int(np.ceil(bottom*sy))))
    save_layered_png(fig, out / "Main Figure 2.png", lower, dpi, crops)
    plt.close(fig)


# Use the full group models for descriptive readouts and the holdout fits for panel d.
def main():
    study = ClinicalStudy(options(__doc__))
    cohorts = {}
    pairs = list(zip((("K08", "BPD"), ("K08", "HC")), study.full_k08()))
    pairs.extend(zip((("K05", "HC"), ("T06", "HC")), full_partner_conditions(study)))
    for (ds, group), model in pairs:
        rows = [r for r in study.records(ds) if r["group"] == group]
        cohorts[ds, group] = rows, readout(model, batch(rows, model.cfg))
    models, test = event_models(study)
    matrices = event_matrices(models, test)
    matrices.to_csv(study.output / "figure2_confusion_matrices.csv", index=False)
    draw_fig2(cohorts, matrices, study.output)


if __name__ == "__main__":
    main()
