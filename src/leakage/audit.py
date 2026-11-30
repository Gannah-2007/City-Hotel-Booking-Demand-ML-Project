"""Automated, re-runnable leakage audit for the three tasks (spec Section 16).

Statistical scans are a safety net, NOT a substitute for reasoning about timing: indirect and temporal leaks often look
harmless one column at a time. Everything here uses TRAIN (fit) and VALIDATION (score) only; the test set stays locked."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.common import save_table
from src.features.builders import feature_lists, used_source_columns
from src.preprocessing.pipelines import QuantileClipper, make_preprocessor
#Rather than just guessing whether leakage exists, it runs structural checks, train-only preprocessing checks,
# shuffled-label sanity tests, single-feature scans, and incremental leakage/split/variant experiments—using
# train and validation only (keeping sp.test locked)

TASKS = ("classification", "regression", "clustering")

#high gradient boosting
def _hgb(task, seed, iters):
    if task == "classification":
        return HistGradientBoostingClassifier(max_iter=iters, early_stopping=False, random_state=seed)
    return HistGradientBoostingRegressor(max_iter=iters, early_stopping=False, random_state=seed)

#fits a preprocessing + gradient-boosting pipeline on the training split and scores it on the validation split for a given feature list
def _fit_score(task, cfg, sp, num, cat, iters=150):
    tgt = cfg["tasks"][task]["target"]
    seed = cfg["project"]["seed"]
    pipe = Pipeline([("pre", make_preprocessor(num, cat, cfg, False)), ("m", _hgb(task, seed, iters))])
    cols = num + cat
    pipe.fit(sp.train[cols], sp.train[tgt])
    if task == "classification":
        p = pipe.predict_proba(sp.val[cols])[:, 1]
        return {"AUC": roc_auc_score(sp.val[tgt], p)}
    p = pipe.predict(sp.val[cols])
    return {"R2": r2_score(sp.val[tgt], p), "MAE": mean_absolute_error(sp.val[tgt], p)}


def run_audit(ctx, cfg, quick=False):
    seed = cfg["project"]["seed"]
    checks = []
    def add(task, name, ok, detail):
        checks.append({"task": task, "check": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    # ---- 0. leakage register ------------------------------------------------------------------------------
    reg = pd.DataFrame(cfg["leakage_register"])
    save_table(reg, cfg, "leakage_register", index=False)
    accounted = used_source_columns(cfg) | set(reg.column)
    unaccounted = sorted(set(ctx.source_cols) - accounted)
    add("all", "Every one of the 31 source columns has an explicit decision", not unaccounted,
        "unaccounted: " + (", ".join(unaccounted) or "none"))

    # ---- 1. per-task feature-set checks -------------------------------------------------------------------
    sources_of = cfg["derived_features"]
    for task in TASKS:
        num, cat = feature_lists(cfg, task)
        banned = set(reg.loc[reg[task].isin(["exclude", "target"]), "column"])
        used = set()
        for f in num + cat: used.update(sources_of.get(f, [f]))
        direct = set(num + cat)
        add(task, "No excluded / target / leaky column is used as a feature", not (direct & banned),
            f"{len(num + cat)} features; banned set size {len(banned)}")
        tgt = cfg["tasks"][task]["target"]
        add(task, "Target is never an input feature", tgt not in direct, f"target = {tgt}")

    # ---- 2. split integrity -------------------------------------------------------------------------------
    for task in ("classification", "regression"):
        sp = ctx.splits[task]
        add(task, "train < validation < test chronologically",
            sp.train.ArrivalDate.max() < sp.val.ArrivalDate.min() and sp.val.ArrivalDate.max() < sp._test.ArrivalDate.min(),
            f"{sp.train.ArrivalDate.max().date()} < {sp.val.ArrivalDate.min().date()}, {sp.val.ArrivalDate.max().date()} < {sp._test.ArrivalDate.min().date()}")
        idx = [set(sp.train.index), set(sp.val.index), set(sp._test.index)]
        add(task, "No row shared between train / validation / test", not (idx[0] & idx[1] or idx[0] & idx[2] or idx[1] & idx[2]), "index sets disjoint")
        add(task, "No exact duplicate record anywhere", not pd.concat([sp.train, sp.val, sp._test]).duplicated(subset=ctx.source_cols).any(),
            "checked on the 31 source columns")
        try:
            _ = sp.test
            add(task, "Final test set is locked in Milestone 1", False, "accessing .test did not raise")
        except PermissionError:
            add(task, "Final test set is locked in Milestone 1", True, "accessing .test raises PermissionError")

    # ---- 2b. the repaired history feature is logically consistent -----------------------------------------
    for task in ("classification", "regression"):
        sp = ctx.splits[task]
        bad = int(((sp.train.PreviousCancellationsAdj > 0) & (sp.train.IsRepeatedGuest == 0)).sum()
                  + ((sp.val.PreviousCancellationsAdj > 0) & (sp.val.IsRepeatedGuest == 0)).sum())
        add(task, "PreviousCancellationsAdj > 0 only for repeated guests", bad == 0, f"{bad} inconsistent rows left in train+val")
    sp = ctx.splits["classification"]
    raw_bad = pd.DataFrame({s: {"inconsistent_rows": int(((f.PreviousCancellations > 0) & (f.IsRepeatedGuest == 0)).sum()),
                                "cancel_rate_of_those": round(float(f.loc[(f.PreviousCancellations > 0) & (f.IsRepeatedGuest == 0), "IsCanceled"].mean()), 3)}
                            for s, f in [("train", sp.train), ("validation", sp.val)]}).T
    save_table(raw_bad, cfg, "leakage_previous_cancellations_by_split")

    # ---- 3. preprocessing statistics come from TRAIN only ------------------------------------------------
    task = "classification"
    sp = ctx.splits[task]
    num, cat = feature_lists(cfg, task)
    pre = make_preprocessor(num, cat, cfg, True).fit(sp.train[num + cat])
    skew = [c for c in num if c in cfg["preprocessing"]["skewed_for_log1p"]]
    clip = pre.named_transformers_["skew"].named_steps["clip"]
    up = cfg["preprocessing"]["winsor_upper"]
    from_train = np.nanquantile(sp.train[skew].astype(float).values, up, axis=0)
    from_all = np.nanquantile(ctx.d[skew].astype(float).values, up, axis=0)
    add(task, "Winsorising limits equal TRAIN-only quantiles", np.allclose(clip.hi_, from_train),
        f"{(~np.isclose(from_train, from_all)).sum()} of {len(skew)} limits would differ if fitted on all data")
    oth = [c for c in num if c not in skew]
    sc = pre.named_transformers_["oth"].named_steps["sc"]
    add(task, "Scaler mean equals TRAIN mean (Adults)", np.isclose(sc.mean_[oth.index("Adults")], sp.train.Adults.mean()),
        f"scaler {sc.mean_[oth.index('Adults')]:.4f}, train {sp.train.Adults.mean():.4f}, all rows {ctx.d.Adults.mean():.4f}")
    ohe = pre.named_transformers_["cat"]
    i = list(ohe.feature_names_in_).index("Agent")
    add(task, "Category levels are those seen in TRAIN (rare ones pooled)", len(ohe.categories_[i]) <= sp.train.Agent.nunique(),
        f"Agent: {len(ohe.categories_[i])} levels learned from train ({sp.train.Agent.nunique()} present), "
        f"{len(ohe.infrequent_categories_[i])} pooled as 'infrequent'")

    # 3b. target encoding (off by default; verified so that switching it on in config can never leak)
    from sklearn.preprocessing import TargetEncoder
    te_pre = make_preprocessor(num, cat, cfg, False, task=task, te_cols=["Country", "Agent"]).fit(sp.train[num + cat], sp.train["IsCanceled"])
    te = te_pre.named_transformers_["hc"]
    assert isinstance(te, TargetEncoder)
    add(task, "Target-encoder statistics come from TRAIN only (target_mean_ == train mean)",
        np.isclose(te.target_mean_, sp.train["IsCanceled"].mean()),
        f"encoder mean {te.target_mean_:.4f}, train {sp.train['IsCanceled'].mean():.4f}, validation {sp.val['IsCanceled'].mean():.4f}")
    unseen = sp.val[num + cat].head(3).copy(); unseen["Country"] = "ZZZ"; unseen["Agent"] = "99999"
    out_u = te_pre.transform(unseen)
    add(task, "Unseen Country / Agent level falls back to the training mean (no crash, no NaN)", not np.isnan(out_u).any(), "ok")
    cnum_, ccat_ = feature_lists(cfg, "clustering")
    clu_pre = make_preprocessor(cnum_, ccat_, cfg, True, task="clustering", te_cols=["Country", "Agent"])
    add("clustering", "Clustering pipeline never contains a supervised (target) encoder",
        "hc" not in [t[0] for t in clu_pre.transformers], "te_cols are ignored for task='clustering'")

    # ---- 4. shuffled-target sanity test --------------------------------------------------------------------
    for task in ("classification", "regression"):
        sp = ctx.splits[task]
        num, cat = feature_lists(cfg, task); tgt = cfg["tasks"][task]["target"]
        y_shuf = sp.train[tgt].sample(frac=1, random_state=seed).values
        pipe = Pipeline([("pre", make_preprocessor(num, cat, cfg, False)), ("m", _hgb(task, seed, 100))])
        pipe.fit(sp.train[num + cat], y_shuf)
        if task == "classification":
            v = roc_auc_score(sp.val[tgt], pipe.predict_proba(sp.val[num + cat])[:, 1])
            add(task, "Shuffled-label test: validation AUC about 0.5", abs(v - .5) < .05, f"AUC = {v:.3f}")
        else:
            v = r2_score(sp.val[tgt], pipe.predict(sp.val[num + cat]))
            add(task, "Shuffled-label test: validation R2 about 0 (or below)", v < .05, f"R2 = {v:.3f}")

    scans, experiments = {}, {}
    if not quick:
        # ---- 5. single-feature scans (kept + excluded candidates) -----------------------------------------
        for task in ("classification", "regression"):
            sp = ctx.splits[task]; num, cat = feature_lists(cfg, task)
            cand_num = ["BookingChanges", "TotalOfSpecialRequests", "RequiredCarParkingSpaces", "RoomMismatch", "StatusDaysFromArrival"]
            cand_cat = ["AssignedRoomType", "ReservationStatus"]
            if task == "regression":
                cand_num = cand_num + ["IsCanceled"]
            rows = []
            for c in num:      rows.append((c, "kept", False))
            for c in cat:      rows.append((c, "kept", True))
            for c in cand_num: rows.append((c, "EXCLUDED", False))
            for c in cand_cat: rows.append((c, "EXCLUDED", True))
            out = []
            for c, kind, is_cat in rows:
                r = _fit_score(task, cfg, sp, [] if is_cat else [c], [c] if is_cat else [], iters=60)
                out.append({"feature": c, "kind": kind, **{f"single_feature_{k}": round(v, 3) for k, v in r.items()}})
            key = "single_feature_AUC" if task == "classification" else "single_feature_R2"
            scan = pd.DataFrame(out).sort_values(key, ascending=False).reset_index(drop=True)
            scans[task] = scan
            save_table(scan, cfg, f"leakage_single_feature_scan_{task}", index=False)
            best = scan[scan.kind == "kept"][key].max()
            thr = .9
            add(task, "No kept feature is a near-perfect predictor on its own", best < thr, f"best kept single-feature {key.split('_')[-1]} = {best:.3f}")
            print(f"  [audit] single-feature scan done for {task}", flush=True)

        # ---- 6. incremental experiments: what is each leak worth? ----------------------------------------
        sp = ctx.splits["classification"]; num, cat = feature_lists(cfg, "classification")
        ex = {"A clean booking-time features (used)": _fit_score("classification", cfg, sp, num, cat),
              "B + BookingChanges, TotalOfSpecialRequests": _fit_score("classification", cfg, sp, num + ["BookingChanges", "TotalOfSpecialRequests"], cat),
              "C + RoomMismatch, RequiredCarParkingSpaces": _fit_score("classification", cfg, sp, num + ["BookingChanges", "TotalOfSpecialRequests", "RoomMismatch", "RequiredCarParkingSpaces"], cat),
              "D + StatusDaysFromArrival (ReservationStatusDate)": _fit_score("classification", cfg, sp, num + ["StatusDaysFromArrival"], cat),
              "E + ReservationStatus": _fit_score("classification", cfg, sp, num, cat + ["ReservationStatus"])}
        hist = ["PreviousCancellationsAdj", "PreviousBookingsNotCanceled", "IsRepeatedGuest"]
        ex["H1 raw (contaminated) PreviousCancellations instead of the repaired feature"] = _fit_score(
            "classification", cfg, sp, [c for c in num if c != "PreviousCancellationsAdj"] + ["PreviousCancellations"], cat)
        ex["H2 all customer-history features dropped"] = _fit_score("classification", cfg, sp, [c for c in num if c not in hist], cat)
        # protocol leakage: random hold-out vs temporal hold-out, with and without duplicates (clean features)
        cols = num + cat; tgt = "IsCanceled"
        for label, frame in [("F random 80/20 hold-out, duplicates kept", ctx.full[ctx.full.TotalGuests > 0]),
                             ("G random 80/20 hold-out, deduplicated", ctx.d)]:
            tr, va = train_test_split(frame, test_size=.2, random_state=seed, stratify=frame[tgt])
            pipe = Pipeline([("pre", make_preprocessor(num, cat, cfg, False)), ("m", _hgb("classification", seed, 150))])
            pipe.fit(tr[cols], tr[tgt]); ex[label] = {"AUC": roc_auc_score(va[tgt], pipe.predict_proba(va[cols])[:, 1])}
        # duplicates sensitivity under the TEMPORAL protocol (same split dates, same clean features)
        allr = ctx.full[(ctx.full.TotalGuests > 0) & (ctx.full.ADR <= cfg["data"]["max_adr"])].sort_values("ArrivalDate", kind="stable")
        vs, ts = pd.Timestamp(cfg["split"]["val_start"]), pd.Timestamp(cfg["split"]["test_start"])
        tr_d, va_d = allr[allr.ArrivalDate < vs], allr[(allr.ArrivalDate >= vs) & (allr.ArrivalDate < ts)]
        pipe = Pipeline([("pre", make_preprocessor(num, cat, cfg, False)), ("m", _hgb("classification", seed, 150))])
        pipe.fit(tr_d[cols], tr_d[tgt])
        ex["I temporal hold-out, duplicates kept in train AND validation"] = {"AUC": roc_auc_score(va_d[tgt], pipe.predict_proba(va_d[cols])[:, 1])}
        ex["J duplicates kept in train only, scored on the deduplicated validation set"] = {"AUC": roc_auc_score(sp.val[tgt], pipe.predict_proba(sp.val[cols])[:, 1])}
        experiments["classification"] = pd.DataFrame(ex).T.round(3)
        save_table(experiments["classification"], cfg, "leakage_experiments_classification")
        print("  [audit] classification experiments done", flush=True)

        sp = ctx.splits["regression"]; num, cat = feature_lists(cfg, "regression")
        post = ["BookingChanges", "TotalOfSpecialRequests", "RequiredCarParkingSpaces"]
        ex = {"A clean booking-time features (used)": _fit_score("regression", cfg, sp, num, cat),
              "B + AssignedRoomType": _fit_score("regression", cfg, sp, num, cat + ["AssignedRoomType"]),
              "C + BookingChanges, SpecialRequests, ParkingSpaces": _fit_score("regression", cfg, sp, num + post, cat),
              "D + IsCanceled (outcome)": _fit_score("regression", cfg, sp, num + ["IsCanceled"], cat),
              "E + all of the above + ReservationStatus": _fit_score("regression", cfg, sp, num + post + ["IsCanceled"], cat + ["AssignedRoomType", "ReservationStatus"])}
        experiments["regression"] = pd.DataFrame(ex).T.round(3)
        save_table(experiments["regression"], cfg, "leakage_experiments_regression")
        print("  [audit] regression experiments done", flush=True)

        # ---- 6b. feature-set variants (strict / default / borderline / extended) on the validation set --------
        for task in ("classification", "regression"):
            sp = ctx.splits[task]; rows = {}
            for variant in ("strict", "default", "borderline", "extended"):
                n_, c_ = feature_lists(cfg, task, variant)
                rows[f"{variant} ({len(n_) + len(c_)} features)"] = _fit_score(task, cfg, sp, n_, c_)
            experiments[f"variants_{task}"] = pd.DataFrame(rows).T.round(3)
            save_table(experiments[f"variants_{task}"], cfg, f"feature_variants_{task}")
        print("  [audit] feature-variant ablation done", flush=True)

    # ---- 7. clustering: structural checks -----------------------------------------------------------------
    cnum, ccat = feature_lists(cfg, "clustering")
    add("clustering", "No outcome / status / post-booking column is used to form clusters",
        not ({"IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType", "BookingChanges",
              "TotalOfSpecialRequests", "RequiredCarParkingSpaces"} & set(cnum + ccat)), f"features: {cnum + ccat}")
    add("clustering", "Contaminated PreviousCancellations is not a clustering feature", "PreviousCancellations" not in cnum,
        "the repaired PreviousCancellationsAdj is used instead")
    add("clustering", "DepositType (near-proxy for cancellation) is not a clustering feature", "DepositType" not in ccat, "excluded; re-test as a sensitivity run in Milestone 2")

    res = pd.DataFrame(checks)
    save_table(res, cfg, "leakage_audit_checks", index=False)
    return res, scans, experiments
