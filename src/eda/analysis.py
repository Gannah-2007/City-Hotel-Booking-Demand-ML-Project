"""Data understanding and EDA. Discipline: data-quality facts (duplicates, missing, invalid values) are structural and
computed on all rows; anything that informs MODELLING (distributions, target relationships, correlations) uses the
TRAINING split only, and no figure shows labels of the locked test months."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.common import save_fig, save_table
from src.data.loader import MONTHS
from src.features.builders import feature_lists

sns.set_theme(style="whitegrid", font_scale=0.9)


def run_eda(ctx, cfg):
    raw, df, full, d = ctx.raw, ctx.df, ctx.full, ctx.d
    cls = ctx.splits["classification"]
    train = cls.train
    tgt = "IsCanceled"
    num_cols = [c for c in ctx.source_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in ctx.source_cols if c not in num_cols]

    # ---------------------------------------------------- 1. dimensions, types, ranges
    overview = pd.Series({
        "rows": len(raw), "source_columns": raw.shape[1], "numeric_columns": len(num_cols),
        "text_columns": len(cat_cols), "memory_MB": round(raw.memory_usage(deep=True).sum() / 1e6, 1),
        "first_arrival": df.ArrivalDate.min().date(), "last_arrival": df.ArrivalDate.max().date(),
        "schema_matches_H2_spec": ctx.schema_report["column_order_matches_spec"],
    }, name="value").to_frame()
    save_table(overview, cfg, "dataset_overview")

    rows = []
    for c in ctx.source_cols:
        s = df[c]; isnum = pd.api.types.is_numeric_dtype(s)
        vc = None if isnum else s.value_counts(normalize=True)
        rows.append(dict(column=c, dtype=str(raw[c].dtype), n_unique=s.nunique(), missing_after_cleaning=int(s.isna().sum()),
                         min=s.min() if isnum else None, median=s.median() if isnum else None,
                         max=s.max() if isnum else None, top_value=None if isnum else vc.index[0],
                         top_share=None if isnum else round(float(vc.iloc[0]), 3)))
    save_table(pd.DataFrame(rows).set_index("column"), cfg, "variable_profile")

    stats = df[num_cols].describe(percentiles=[.01, .25, .5, .75, .99]).T
    stats["skew"] = df[num_cols].skew()
    save_table(stats.round(3), cfg, "summary_numeric")
    save_table(pd.DataFrame({c: {"n_unique": df[c].nunique(), "top": df[c].value_counts().index[0],
                                 "top_share": round(df[c].value_counts(normalize=True).iloc[0], 3)}
                             for c in cat_cols if c != "ReservationStatusDate"}).T, cfg, "summary_categorical")

    # ---------------------------------------------------- 2. hidden missing values / padding
    hidden = []
    for c in cat_cols:
        s = raw[c]
        hidden.append(dict(column=c, pandas_detects_missing=int(s.isna().sum()),
                           NULL_strings_after_strip=int((s.str.strip() == "NULL").sum()),
                           values_with_padding=int((s.dropna() != s.dropna().str.strip()).sum())))
    hidden = pd.DataFrame(hidden).set_index("column")
    save_table(hidden[(hidden.NULL_strings_after_strip > 0) | (hidden.values_with_padding > 0) | (hidden.pandas_detects_missing > 0)],
               cfg, "hidden_missing_and_padding")
    miss = pd.DataFrame({"missing_n": [df.Children.isna().sum(), df.Country.isna().sum(), df.Agent.isna().sum(), df.Company.isna().sum()]},
                        index=["Children", "Country", "Agent", "Company"])
    miss["missing_pct"] = (miss.missing_n / len(df) * 100).round(2)
    save_table(miss, cfg, "missing_values")

    card = df[[c for c in cat_cols if c != "ReservationStatusDate"]].nunique().sort_values()
    save_table(card.to_frame("n_unique"), cfg, "cardinality")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    m = miss.sort_values("missing_pct")
    ax[0].barh(m.index, m.missing_pct, color="#c0504d"); ax[0].set_xscale("symlog", linthresh=.01)
    for i, (n, p) in enumerate(zip(m.missing_n, m.missing_pct)): ax[0].text(p, i, f" {p}% (n={n:,})", va="center")
    ax[0].set_xlim(0, 400); ax[0].set_title("Missing values (incl. padded 'NULL' markers)"); ax[0].set_xlabel("% of rows (symlog)")
    ax[1].barh(card.index, card.values, color="#4f81bd"); ax[1].set_xscale("log")
    for i, v in enumerate(card.values): ax[1].text(v, i, f" {v}", va="center")
    ax[1].set_title("Category cardinality"); ax[1].set_xlim(1, 900)
    save_fig(fig, cfg, "fig01_missing_cardinality")

    # ---------------------------------------------------- 3. duplicates, invalid / unusual values
    dup = pd.DataFrame({"rows": df.groupby(tgt).size(), "duplicate_rows": df.groupby(tgt).is_duplicate.sum(),
                        "duplicate_share": df.groupby(tgt).is_duplicate.mean().round(3)})
    dup.loc["all"] = [len(df), int(df.is_duplicate.sum()), round(df.is_duplicate.mean(), 3)]
    save_table(dup, cfg, "duplicates_summary")
    invalid = pd.Series({
        "exact duplicates (31 source columns identical)": int(df.is_duplicate.sum()),
        "zero guests (adults+children+babies = 0)": int((full.TotalGuests == 0).sum()),
        "zero nights": int((full.TotalNights == 0).sum()),
        "ADR == 0": int((df.ADR == 0).sum()),
        "ADR == 0 and not Complementary": int(((df.ADR == 0) & (df.MarketSegment != "Complementary")).sum()),
        "ADR > 1000": int((df.ADR > 1000).sum()),
        "Babies >= 3": int((df.Babies >= 3).sum()),
        "MarketSegment / DistributionChannel == 'Undefined'": int(((df.MarketSegment == "Undefined") | (df.DistributionChannel == "Undefined")).sum()),
        "PreviousCancellations > 0 but not a repeated guest": int(((df.PreviousCancellations > 0) & (df.IsRepeatedGuest == 0)).sum()),
        "negative values in any numeric column": int((df[num_cols] < 0).sum().sum()),
        "unparsed arrival dates": int(df.ArrivalDate.isna().sum()),
        "ArrivalDateWeekNumber != ISO week of the date": int((df.ArrivalDate.dt.isocalendar().week.astype(int) != df.ArrivalDateWeekNumber).sum()),
    }, name="rows")
    save_table(invalid.to_frame(), cfg, "invalid_or_unusual")
    save_table(ctx.row_log, cfg, "row_filtering", index=False)
    reg = ctx.frames["regression"]
    save_table(pd.DataFrame({"rows_removed_for_regression_only": [len(d) - len(reg)]},
                            index=["ADR == 0 outside Complementary (missing price)"]), cfg, "row_filtering_regression")

    # ---------------------------------------------------- 4. split summary (no test labels shown)
    sp = ctx.splits["classification"]
    spl = pd.DataFrame({name: dict(rows=len(x), first=x.ArrivalDate.min().date(), last=x.ArrivalDate.max().date())
                        for name, x in [("train", sp.train), ("val", sp.val), ("test (locked)", sp._test)]}).T
    spl["cancel_rate"] = [round(sp.train[tgt].mean(), 3), round(sp.val[tgt].mean(), 3), "locked"]
    spl["mean_ADR"] = [round(sp.train.ADR.mean(), 2), round(sp.val.ADR.mean(), 2), "locked"]
    save_table(spl, cfg, "split_summary")
    mo = d.groupby(d.ArrivalDate.dt.to_period("M").dt.to_timestamp()).agg(n=(tgt, "size"))
    vs, ts = pd.Timestamp(cfg["split"]["val_start"]), pd.Timestamp(cfg["split"]["test_start"])
    tv = pd.concat([sp.train, sp.val])
    cr = tv.groupby(tv.ArrivalDate.dt.to_period("M").dt.to_timestamp())[tgt].mean()
    fig, a = plt.subplots(figsize=(12, 4))
    a.bar(mo.index, mo.n, width=25, color=["#4f81bd" if t < vs else "#f79646" if t < ts else "#c0504d" for t in mo.index])
    a.set_ylabel("bookings (deduplicated)")
    b = a.twinx(); b.plot(cr.index, cr.values, "k-o", ms=3); b.set_ylim(0, 1); b.grid(False)
    b.set_ylabel("cancellation rate (train+val only)")
    a.set_title("Temporal split: blue = train, orange = validation, red = test (locked, labels not shown)")
    save_fig(fig, cfg, "fig09_time_split")

    # ---------------------------------------------------- 5. skew and outliers (training split)
    skew_cols = cfg["preprocessing"]["skewed_for_log1p"]
    chk = skew_cols + ["ADR"]
    sk = pd.DataFrame({"skew_raw": train[chk].skew(), "skew_after_log1p": np.log1p(train[chk]).skew()})
    sk.loc["ADR (before removing the 5400 row)", "skew_raw"] = full.ADR.skew()
    q1, q3 = train[chk].quantile(.25), train[chk].quantile(.75); iqr = q3 - q1
    sk["pct_outside_1.5IQR"] = (((train[chk] > q3 + 1.5 * iqr) | (train[chk] < q1 - 1.5 * iqr)).mean() * 100).round(2)
    sk["p99.9"], sk["max"] = train[chk].quantile(.999), train[chk].max()
    save_table(sk.round(2), cfg, "skew_outliers")

    cols = ["LeadTime", "TotalNights", "DaysInWaitingList", "PreviousCancellationsAdj", "Babies", "ADR"]
    fig, ax = plt.subplots(2, 6, figsize=(17, 5))
    for j, c in enumerate(cols):
        x = train[c]
        ax[0, j].hist(x.clip(upper=x.quantile(.995)), bins=40, color="#4f81bd"); ax[0, j].set_title(f"{c}\nskew={x.skew():.1f}")
        ax[1, j].hist(np.log1p(x), bins=40, color="#9bbb59"); ax[1, j].set_title(f"log1p  skew={np.log1p(x).skew():.1f}")
    ax[0, 0].set_ylabel("raw (clipped at p99.5 for display)"); ax[1, 0].set_ylabel("log1p")
    save_fig(fig, cfg, "fig03_skew_log_transform")

    cols = ["LeadTime", "ADR", "TotalNights", "TotalGuests", "DaysInWaitingList", "PreviousCancellationsAdj"]
    fig, ax = plt.subplots(2, 3, figsize=(13, 5))
    for a, c in zip(ax.ravel(), cols):
        x = train[c]; q1_, q3_ = x.quantile([.25, .75]); i = q3_ - q1_
        pct = ((x > q3_ + 1.5 * i) | (x < q1_ - 1.5 * i)).mean() * 100
        sns.boxplot(x=x, ax=a, color="#8064a2", fliersize=2); a.set_title(f"{c}: {pct:.1f}% beyond 1.5*IQR, max={x.max():,.0f}")
    save_fig(fig, cfg, "fig04_outliers")

    # ---------------------------------------------------- 6. distributions of every modelling feature (training split)
    numv, catv = feature_lists(cfg, "classification")
    numv = list(dict.fromkeys(numv + ["ArrivalWeekOfYear"]))
    n = len(numv); ncol = 5; nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(18, 3 * nrow))
    for a, c in zip(ax.ravel(), numv):
        x = train[c]
        if x.nunique() <= 12: x.value_counts().sort_index().plot.bar(ax=a, color="#4f81bd", rot=0)
        else: a.hist(x.clip(upper=x.quantile(.995)), bins=40, color="#4f81bd")
        a.set_title(c)
    for a in ax.ravel()[n:]: a.axis("off")
    save_fig(fig, cfg, "fig02_numeric_distributions")
    low = [c for c in catv if train[c].nunique() <= 15]
    fig, ax = plt.subplots(2, 4, figsize=(18, 7))
    for a, c in zip(ax.ravel(), low):
        train[c].value_counts(normalize=True).sort_values().plot.barh(ax=a, color="#9bbb59"); a.set_title(f"{c} (share of rows)")
    for a in ax.ravel()[len(low):]: a.axis("off")
    save_fig(fig, cfg, "fig05_categorical_distributions")

    # ---------------------------------------------------- 7. relationship with IsCanceled (training split)
    base = train[tgt].mean(); fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    def rate_plot(a, key, title, order=None, rot=0):
        r = train.groupby(key)[tgt].agg(["mean", "size"]); r = r.loc[order] if order is not None else r.sort_values("mean")
        a.bar(r.index.astype(str), r["mean"], color="#4f81bd"); a.axhline(base, color="k", ls="--", lw=1)
        a.set_title(title); a.set_ylabel("cancellation rate"); a.tick_params(axis="x", rotation=rot)
        for i, nn in enumerate(r["size"]): a.text(i, r["mean"].iloc[i], f"n={nn:,}", ha="center", va="bottom", fontsize=7)
    rate_plot(ax[0, 0], "DepositType", "Deposit type"); rate_plot(ax[0, 1], "MarketSegment", "Market segment", rot=40)
    rate_plot(ax[0, 2], "CustomerType", "Customer type")
    top = train.Country.value_counts().index[:10]
    r = train[train.Country.isin(top)].groupby("Country")[tgt].agg(["mean", "size"]).sort_values("size", ascending=False)
    ax[1, 0].bar(r.index, r["mean"], color="#4f81bd"); ax[1, 0].axhline(base, color="k", ls="--", lw=1); ax[1, 0].set_title("Top-10 countries")
    rr = train.groupby(pd.cut(train.LeadTime, [-1, 7, 30, 90, 180, 365, 700]))[tgt].mean()
    ax[1, 1].bar(rr.index.astype(str), rr.values, color="#4f81bd"); ax[1, 1].axhline(base, color="k", ls="--", lw=1)
    ax[1, 1].set_title("Lead time (days)"); ax[1, 1].tick_params(axis="x", rotation=30)
    rate_plot(ax[1, 2], "ArrivalMonth", "Arrival month", order=[m for m in MONTHS if m in set(train.ArrivalMonth)], rot=40)
    save_fig(fig, cfg, "fig06_cancellation_by_category")

    # ---------------------------------------------------- 8. ADR (regression target) analysis (training split of regression)
    rtrain = ctx.splits["regression"].train
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    ax[0, 0].hist(rtrain.ADR, bins=60, color="#4f81bd"); ax[0, 0].set_title(f"ADR (train): skew={rtrain.ADR.skew():.2f}")
    ax[0, 1].hist(np.log1p(rtrain.ADR), bins=60, color="#9bbb59"); ax[0, 1].set_title(f"log1p(ADR): skew={np.log1p(rtrain.ADR).skew():.2f}")
    order = [m for m in MONTHS if m in set(rtrain.ArrivalMonth)]
    sns.boxplot(data=rtrain, x="ArrivalMonth", y="ADR", order=order, ax=ax[0, 2], color="#f79646", fliersize=1)
    ax[0, 2].tick_params(axis="x", rotation=60); ax[0, 2].set_title("ADR by arrival month (seasonality)")
    sns.boxplot(data=rtrain, x="MarketSegment", y="ADR", ax=ax[1, 0], color="#8064a2", fliersize=1)
    ax[1, 0].tick_params(axis="x", rotation=40); ax[1, 0].set_title("ADR by market segment")
    sns.boxplot(data=rtrain, x="ReservedRoomType", y="ADR", ax=ax[1, 1], color="#4bacc6", fliersize=1); ax[1, 1].set_title("ADR by reserved room type")
    tv = pd.concat([ctx.splits["regression"].train, ctx.splits["regression"].val])
    mm = tv.groupby(tv.ArrivalDate.dt.to_period("M").dt.to_timestamp()).ADR.mean()
    ax[1, 2].plot(mm.index, mm.values, "o-"); ax[1, 2].set_title("Mean ADR per arrival month (train+val)")
    save_fig(fig, cfg, "fig07_adr_analysis")
    save_table(pd.DataFrame({"train": rtrain.ADR.describe(), "val": ctx.splits["regression"].val.ADR.describe()}).round(2),
               cfg, "adr_summary")

    # ---------------------------------------------------- 9. correlation (training split)
    corr = train[numv + [tgt]].corr(method="spearman")
    fig = plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 6})
    plt.title("Spearman correlation, training split (booking-time features + IsCanceled)")
    save_fig(fig, cfg, "fig08_correlation")
    pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().rename("spearman").reset_index()
    pairs.columns = ["a", "b", "spearman"]
    save_table(pairs[pairs.spearman.abs() > .6].sort_values("spearman", key=abs, ascending=False).round(2), cfg, "correlated_pairs", index=False)
    save_table(corr[tgt].drop(tgt).sort_values(key=abs, ascending=False).round(3).to_frame("spearman_with_IsCanceled"), cfg, "correlation_with_target")

    # ---------------------------------------------------- 10. leakage evidence (all rows: structural, not performance)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    pd.crosstab(full[tgt], full.ReservationStatus).plot.bar(stacked=True, ax=ax[0], rot=0)
    ax[0].set_title("ReservationStatus vs IsCanceled\n(perfect separation)")
    for t, c in [(0, "#4f81bd"), (1, "#c0504d")]:
        ax[1].hist(full.loc[full[tgt] == t, "StatusDaysFromArrival"].clip(-300, 60), bins=60, alpha=.6, color=c, label=f"IsCanceled={t}")
    ax[1].legend(); ax[1].set_title("ReservationStatusDate - ArrivalDate (days)")
    full.groupby("RoomMismatch")[tgt].mean().plot.bar(ax=ax[2], rot=0, color="#9bbb59"); ax[2].set_title("Cancel rate: reserved != assigned room")
    full.groupby(tgt)[["RequiredCarParkingSpaces", "BookingChanges", "TotalOfSpecialRequests"]].mean().T.plot.bar(ax=ax[3], rot=20)
    ax[3].set_title("Mean of post-booking variables by outcome")
    save_fig(fig, cfg, "fig10_leakage_evidence")
    # ---------------------------------------------------- 11. the PreviousCancellations contamination (train + val rows only)
    tv = pd.concat([ctx.splits["classification"].train, ctx.splits["classification"].val])
    grp = np.select([tv.PreviousCancellations == 0, (tv.PreviousCancellations > 0) & (tv.IsRepeatedGuest == 1)],
                    ["PrevCancel = 0", "PrevCancel > 0, repeated guest"], "PrevCancel > 0, NOT repeated (impossible)")
    t = tv.groupby(grp)[tgt].agg(["size", "mean"]).rename(columns={"size": "rows", "mean": "cancel_rate"}).round(3)
    save_table(t, cfg, "previous_cancellations_contamination")
    by_year = tv[(tv.PreviousCancellations > 0) & (tv.IsRepeatedGuest == 0)].groupby("ArrivalDateYear")[tgt].agg(["size", "mean"]).round(3)
    save_table(by_year.rename(columns={"size": "rows", "mean": "cancel_rate"}), cfg, "previous_cancellations_contamination_by_year")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    order = ["PrevCancel = 0", "PrevCancel > 0, repeated guest", "PrevCancel > 0, NOT repeated (impossible)"]
    ax.bar(range(3), t.loc[order, "cancel_rate"], color=["#4f81bd", "#9bbb59", "#c0504d"]); ax.set_xticks(range(3))
    ax.set_xticklabels(["no previous\ncancellations", "previous cancellations,\nrepeated guest", "previous cancellations,\nNOT a repeated guest"], fontsize=8)
    for i, o in enumerate(order): ax.text(i, t.loc[o, "cancel_rate"], f"n={int(t.loc[o, 'rows']):,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("cancellation rate"); ax.set_title("Outcome-contaminated counter (train + val rows)")
    save_fig(fig, cfg, "fig11_previous_cancellations")
    print("  [eda] tables and figures written", flush=True)
    from src.eda.extended import run_extended_eda          # duplicates profile, Cramer's V, MI, trends, PCA preview, outliers, drift
    run_extended_eda(ctx, cfg)
