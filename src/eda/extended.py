"""Extended data understanding (Milestone 1, second EDA module).

Discipline is the same as eda/analysis.py: anything that informs MODELLING uses the TRAINING split (or train+validation
for time-based views); nothing here reads a label from the locked test months.

  fig12 duplicates vs unique bookings        fig13 Cramer's V (categorical association)
  fig14 mutual information + Spearman vs targets   fig15 monthly temporal trends
  fig16 PCA explained-variance preview       fig17 ADR outliers per market segment
  fig18 train -> validation drift (PSI / KS) table preprocessing_by_model_family
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import OrdinalEncoder

from src.common import save_fig, save_table
from src.features.builders import feature_lists
from src.preprocessing.pipelines import FAMILY_PREPROCESSING, make_preprocessor

sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, GREEN, RED, ORANGE = "#4f81bd", "#9bbb59", "#c0504d", "#f79646"


# ------------------------------------------------------------------------------------------------ helpers
def cramers_v(x, y):
    """Bias-corrected Cramer's V (Bergsma 2013): 0 = independent, 1 = perfectly associated."""
    ct = pd.crosstab(x, y)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    n = ct.values.sum()
    chi2 = chi2_contingency(ct, correction=False)[0]
    r, k = ct.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(1e-12, min(kc - 1, rc - 1))))


def _psi_from_props(e, a, eps=1e-4):
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(expected, actual, bins=10):
    """Population Stability Index. Bins are TRAIN quantiles; few-valued columns use their values as the bins."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if len(np.unique(expected)) <= bins:
        cats = np.union1d(np.unique(expected), np.unique(actual))
        e = np.array([(expected == c).mean() for c in cats]); a = np.array([(actual == c).mean() for c in cats])
        return _psi_from_props(e, a)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    return _psi_from_props(e, a)


def psi_categorical(expected, actual):
    cats = pd.Index(expected.unique())
    e = expected.value_counts(normalize=True).reindex(cats).fillna(0).values
    a = actual.value_counts(normalize=True).reindex(cats).fillna(0).values
    a_other = 1 - a.sum()                                   # validation levels never seen in training
    return _psi_from_props(np.append(e, 0.0), np.append(a, a_other))


def _top_levels(s, k=15):
    keep = s.value_counts().index[:k]
    return s.where(s.isin(keep), "Other")


def _flag(psi):
    return "major shift" if psi >= 0.25 else "moderate shift" if psi >= 0.10 else "stable"


# ------------------------------------------------------------------------------------------------ analyses
def duplicates_profile(ctx, cfg):
    """Are the 25,902 exact duplicates ordinary bookings or a different population? (pre-test months only)."""
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    df = ctx.full[(ctx.full.ArrivalDate < test_start)].copy()
    df["group"] = np.where(df.is_duplicate, "duplicate copy", "unique booking")
    g = df.groupby("group")
    prof = pd.DataFrame({
        "rows": g.size(), "share_of_rows_%": (g.size() / len(df) * 100).round(1),
        "cancel_rate": g.IsCanceled.mean().round(3), "mean_ADR": g.ADR.mean().round(1),
        "median_LeadTime": g.LeadTime.median(), "mean_LeadTime": g.LeadTime.mean().round(1),
        "mean_TotalNights": g.TotalNights.mean().round(2),
        "share_NonRefund_deposit_%": (g.DepositType.apply(lambda s: (s == "Non Refund").mean()) * 100).round(1),
        "share_repeated_guest_%": (g.IsRepeatedGuest.mean() * 100).round(1)}).T
    save_table(prof, cfg, "duplicates_profile")
    mix = pd.crosstab(df.MarketSegment, df.group, normalize="columns").mul(100).round(1)
    save_table(mix, cfg, "duplicates_market_segment_mix")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for lab, col in (("unique booking", BLUE), ("duplicate copy", RED)):
        ax[0].hist(df.loc[df.group == lab, "LeadTime"].clip(upper=500), bins=50, alpha=.6, density=True, color=col, label=lab)
    ax[0].set_title("Lead time (clipped at 500 d)"); ax[0].legend()
    mix.plot.bar(ax=ax[1], color=[RED, BLUE], rot=40); ax[1].set_title("Market-segment mix (% of group)"); ax[1].set_ylabel("%")
    ax[2].bar(prof.columns, prof.loc["cancel_rate"].values, color=[RED, BLUE])
    ax[2].set_title("Cancellation rate"); ax[2].set_ylim(0, 1)
    for i, v in enumerate(prof.loc["cancel_rate"]): ax[2].text(i, v, f"{v:.2f}", ha="center", va="bottom")
    fig.suptitle("Exact duplicates are a different population (mostly cancelled, long lead time): keeping them inflates the signal")
    save_fig(fig, cfg, "fig12_duplicates_profile")


def categorical_association(ctx, cfg):
    train = ctx.splits["classification"].train
    _, cats = feature_lists(cfg, "classification")
    cols = cats + ["IsCanceled"]
    X = train[cols].copy()
    for c in ("Country", "Agent"):
        X[c] = _top_levels(X[c])                        # 166 / 184 levels would make V unstable: top 15 + Other
    X["IsCanceled"] = X["IsCanceled"].map({0: "stays", 1: "cancels"})
    V = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            V.loc[a, b] = V.loc[b, a] = cramers_v(X[a], X[b])
    save_table(V.round(3), cfg, "cramers_v")
    tgt = V["IsCanceled"].drop("IsCanceled").sort_values(ascending=False).round(3).to_frame("cramers_v_with_IsCanceled")
    save_table(tgt, cfg, "cramers_v_with_target")
    pairs = V.where(np.triu(np.ones(V.shape, bool), 1)).stack().rename("cramers_v").reset_index()
    pairs.columns = ["a", "b", "cramers_v"]
    save_table(pairs[(pairs.cramers_v > .4) & (pairs.b != "IsCanceled")].sort_values("cramers_v", ascending=False).round(3),
               cfg, "cramers_v_redundant_pairs", index=False)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(V, vmin=0, vmax=1, cmap="viridis", annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Cramer's V (bias-corrected), training split; Country/Agent grouped to top 15 + Other")
    save_fig(fig, cfg, "fig13_cramers_v")


def dependence_with_targets(ctx, cfg, seed):
    """Mutual information (captures non-linear / categorical dependence) + Spearman, each against its own target."""
    out, n_max = {}, 20000
    for task, tgt, fn in (("classification", "IsCanceled", mutual_info_classif), ("regression", "ADR", mutual_info_regression)):
        train = ctx.splits[task].train
        num, cat = feature_lists(cfg, task)
        s = train.sample(min(n_max, len(train)), random_state=seed)
        X = s[num + cat].copy()
        X[cat] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(X[cat].astype(str))
        mi = fn(X.astype(float), s[tgt], discrete_features=[c in cat or train[c].nunique() <= 12 for c in X.columns], random_state=seed)
        out[task] = pd.Series(mi, index=X.columns, name=f"MI_{tgt}")
    mi = pd.concat(out.values(), axis=1)
    rho = ctx.splits["regression"].train[feature_lists(cfg, "regression")[0] + ["ADR"]].corr(method="spearman")["ADR"].drop("ADR")
    mi["spearman_with_ADR"] = rho
    mi = mi.round(4)
    save_table(mi.sort_values("MI_IsCanceled", ascending=False), cfg, "mutual_information")
    fig, ax = plt.subplots(1, 3, figsize=(17, 6.5))
    for a, col, color, title in ((ax[0], "MI_IsCanceled", BLUE, "Mutual information with IsCanceled"),
                                 (ax[1], "MI_ADR", GREEN, "Mutual information with ADR"),
                                 (ax[2], "spearman_with_ADR", ORANGE, "Spearman correlation with ADR")):
        v = mi[col].dropna().sort_values()
        a.barh(v.index, v.values, color=color); a.set_title(title, fontsize=10)
    fig.suptitle("Dependence of each modelling feature on the targets (training split). MI is inflated for high-cardinality columns "
                 "(Country, Agent).", fontsize=9)
    save_fig(fig, cfg, "fig14_dependence_with_targets")


def temporal_trends(ctx, cfg):
    sp = ctx.splits["classification"]
    tv = pd.concat([sp.train, sp.val])                                     # test months excluded
    m = tv.groupby(tv.ArrivalDate.dt.to_period("M").dt.to_timestamp()).agg(
        bookings=("IsCanceled", "size"), cancel_rate=("IsCanceled", "mean"), mean_ADR=("ADR", "mean"),
        mean_LeadTime=("LeadTime", "mean"), share_NonRefund=("DepositType", lambda s: (s == "Non Refund").mean()),
        share_repeated=("IsRepeatedGuest", "mean"), share_groups=("MarketSegment", lambda s: (s == "Groups").mean()))
    save_table(m.round(3), cfg, "monthly_trend")
    vs = pd.Timestamp(cfg["split"]["val_start"])
    fig, ax = plt.subplots(2, 3, figsize=(16, 7), sharex=True)
    for a, col, title, color in zip(ax.ravel(), ["bookings", "cancel_rate", "mean_ADR", "mean_LeadTime", "share_NonRefund", "share_groups"],
                                    ["Bookings per arrival month (deduplicated)", "Cancellation rate", "Mean ADR", "Mean lead time (days)",
                                     "Share of Non-Refund deposits", "Share of Groups segment"], [BLUE, RED, GREEN, ORANGE, "#8064a2", "#4bacc6"]):
        a.plot(m.index, m[col], "o-", ms=3, color=color); a.axvline(vs, color="k", ls="--", lw=1); a.set_title(title)
        a.tick_params(axis="x", rotation=40)
    ax[0, 0].text(vs, ax[0, 0].get_ylim()[1], " validation starts", va="top", fontsize=8)
    fig.suptitle("Monthly trends, train + validation (test months excluded): level shifts here are what a random split would hide")
    save_fig(fig, cfg, "fig15_temporal_trends")


def pca_preview(ctx, cfg, seed):
    """How many principal components would the supervised matrix need? (preview for the Milestone-2 PCA experiments)."""
    sp = ctx.splits["classification"]
    num, cat = feature_lists(cfg, "classification")
    pre = make_preprocessor(num, cat, cfg, True, task="classification").fit(sp.train[num + cat], sp.train["IsCanceled"])
    X = pre.transform(sp.train[num + cat])
    pca = PCA(random_state=seed).fit(X)
    evr = pca.explained_variance_ratio_; cum = np.cumsum(evr)
    n = min(40, len(evr))
    tab = pd.DataFrame({"explained_variance_ratio": evr[:n], "cumulative": cum[:n]}, index=[f"PC{i + 1}" for i in range(n)]).round(4)
    save_table(tab, cfg, "pca_explained_variance")
    need = pd.Series({f"{int(t * 100)}%": int(np.searchsorted(cum, t) + 1) for t in (.8, .9, .95, .99)}, name="components_needed")
    need["matrix_columns"] = X.shape[1]
    save_table(need.to_frame(), cfg, "pca_components_needed")
    try:
        names = pre.get_feature_names_out()
    except Exception:
        names = np.array([f"x{i}" for i in range(X.shape[1])])
    load = pd.DataFrame({f"PC{k + 1}": pd.Series(pca.components_[k], index=names).abs().sort_values(ascending=False).head(8).round(3).reset_index()
                         .apply(lambda r: f"{r.iloc[0]} ({r.iloc[1]})", axis=1) for k in range(3)})
    save_table(load, cfg, "pca_top_loadings", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].bar(range(1, n + 1), evr[:n], color=BLUE); ax[0].set_xlabel("component"); ax[0].set_title("Scree plot (first 40)")
    ax[1].plot(range(1, len(cum) + 1), cum, color=GREEN)
    for t in (.9, .95, .99):
        k = int(np.searchsorted(cum, t) + 1); ax[1].axhline(t, color="k", ls=":", lw=.8); ax[1].text(len(cum), t, f" {k} comps", va="bottom", ha="right", fontsize=8)
    ax[1].set_xlabel("components kept"); ax[1].set_title(f"Cumulative variance ({X.shape[1]}-column scaled matrix, fit on TRAIN only)")
    save_fig(fig, cfg, "fig16_pca_preview")


def adr_outliers_by_segment(ctx, cfg):
    """Tukey fences WITHIN each market segment: a 300 EUR night is normal for one segment and an outlier for another."""
    r = ctx.splits["regression"].train
    rows = []
    for seg, g in r.groupby("MarketSegment"):
        if len(g) < 50:
            continue
        q1, q3 = g.ADR.quantile([.25, .75]); iqr = q3 - q1
        rows.append(dict(MarketSegment=seg, rows=len(g), median=g.ADR.median(), Q1=q1, Q3=q3, IQR=iqr,
                         fence_1p5=q3 + 1.5 * iqr, fence_3p0=q3 + 3 * iqr,
                         pct_above_1p5=round((g.ADR > q3 + 1.5 * iqr).mean() * 100, 2),
                         n_above_3p0=int((g.ADR > q3 + 3 * iqr).sum()), max=g.ADR.max()))
    tab = pd.DataFrame(rows).set_index("MarketSegment").round(1).sort_values("rows", ascending=False)
    p999 = float(r.ADR.quantile(cfg["preprocessing"]["winsor_upper"]))
    tab.loc["ALL (global)", ["rows", "median", "max"]] = [len(r), r.ADR.median(), r.ADR.max()]
    tab["global_winsor_limit_p99.9"] = round(p999, 1)
    save_table(tab, cfg, "adr_outliers_by_segment")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    segs = [s for s in tab.index if s != "ALL (global)"]
    sns.boxplot(data=r[r.MarketSegment.isin(segs)], x="MarketSegment", y="ADR", order=segs, ax=ax, color=ORANGE, fliersize=2, whis=1.5)
    ax.axhline(p999, color=RED, ls="--", lw=1, label=f"global winsor limit (p{cfg['preprocessing']['winsor_upper'] * 100:g}) = {p999:.0f}")
    ax.legend(); ax.tick_params(axis="x", rotation=30)
    ax.set_title("ADR by market segment (regression training rows): outliers are segment-specific, not global")
    save_fig(fig, cfg, "fig17_adr_outliers_by_segment")


def drift_train_vs_val(ctx, cfg):
    """Train -> validation drift (PSI + KS). Validation only: the locked test months are never inspected.

    Validation covers Jan-Apr 2017 while training covers every calendar month, so a naive comparison reports pure
    SEASONALITY as drift (ArrivalMonth PSI > 6). The verdict therefore uses the seasonally matched PSI: validation versus
    the training rows of the same calendar months (Jan-Apr 2016). The unmatched PSI is kept for transparency."""
    sp = ctx.splits["classification"]
    tr, va = sp.train, sp.val
    tr_same = tr[tr.ArrivalDate.dt.month.isin(sorted(va.ArrivalDate.dt.month.unique()))]
    num, cat = feature_lists(cfg, "classification")
    rows = []
    for c in num:
        ks = ks_2samp(tr_same[c], va[c])
        rows.append(dict(feature=c, kind="numeric", psi_seasonal=psi_numeric(tr_same[c], va[c]), psi_all_train=psi_numeric(tr[c], va[c]),
                         ks_stat=ks.statistic, ks_p=ks.pvalue))
    for c in cat:
        rows.append(dict(feature=c, kind="categorical", psi_seasonal=psi_categorical(tr_same[c], va[c]),
                         psi_all_train=psi_categorical(tr[c], va[c]), ks_stat=np.nan, ks_p=np.nan))
    tab = pd.DataFrame(rows)
    tab["verdict"] = tab.psi_seasonal.map(_flag)
    tab = tab.sort_values("psi_seasonal", ascending=False).round(4).reset_index(drop=True)
    save_table(tab, cfg, "drift_train_vs_val", index=False)
    tgt = pd.DataFrame({"train (all)": [tr.IsCanceled.mean(), tr.ADR.mean()],
                        "train (same calendar months)": [tr_same.IsCanceled.mean(), tr_same.ADR.mean()],
                        "validation": [va.IsCanceled.mean(), va.ADR.mean()]}, index=["cancel_rate", "mean_ADR"]).round(3)
    save_table(tgt, cfg, "drift_targets")
    fig, ax = plt.subplots(figsize=(9, 7))
    t = tab[::-1]
    ax.barh(t.feature, t.psi_seasonal, color=t.psi_seasonal.map(lambda p: RED if p >= .25 else ORANGE if p >= .10 else GREEN))
    for x_, ls in ((.10, ":"), (.25, "--")): ax.axvline(x_, color="k", ls=ls, lw=1)
    ax.set_xlabel("PSI vs the same calendar months of training  (< 0.10 stable, 0.10-0.25 moderate, > 0.25 major)")
    ax.set_title(f"Feature drift, train -> validation, seasonally matched\n(cancel rate {tr_same.IsCanceled.mean():.1%} -> {va.IsCanceled.mean():.1%})")
    save_fig(fig, cfg, "fig18_drift_train_vs_val")


def preprocessing_family_table(cfg):
    t = pd.DataFrame(FAMILY_PREPROCESSING, columns=["model_family", "models", "scaled_pipeline", "numeric_treatment",
                                                     "categorical_treatment", "rationale"])
    save_table(t, cfg, "preprocessing_by_model_family", index=False)


def run_extended_eda(ctx, cfg):
    seed = cfg["project"]["seed"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in (duplicates_profile, categorical_association, temporal_trends, adr_outliers_by_segment, drift_train_vs_val):
            fn(ctx, cfg)
        dependence_with_targets(ctx, cfg, seed)
        pca_preview(ctx, cfg, seed)
        preprocessing_family_table(cfg)
    print("  [eda] extended tables and figures written (fig12-fig18)", flush=True)
