"""Deterministic, row-wise feature construction (no statistic is learned from the data)."""
import numpy as np
import pandas as pd


def add_features(df):
    d = df.copy()
    #generates the derived columns
    # constant, non-data-derived fills (documented in the report)
    d["Children"] = d["Children"].fillna(0)                   # 4 rows; 0 is the mode (96%), in children when data doesn't exists it has the value 0
    d["Country"] = d["Country"].fillna("Unknown")             # 24 rows -> own level, in country when it is missing it has "unknown"
    d["Agent"] = d["Agent"].fillna("NoAgent").astype(str).str.replace(r"\.0$", "", regex=True)#fill the no agent with null and remove floating point as it is a label not a number
    # derived features
    d["HasCompany"] = d["Company"].notna().astype(int)
    d["HasAgent"] = (d["Agent"] != "NoAgent").astype(int)     # NULL Agent = booked directly (a real state, not noise)
    # PreviousCancellations > 0 for a guest flagged as NOT repeated is logically impossible and is cancelled ~99.9% of the
    # time (686 training rows, 0 validation rows): the PMS counter is contaminated by the outcome.
    # Repair: only trust the history of repeated guests. Uses booking-time columns only, so it is leakage-free and reproducible.
    d["PreviousCancellationsAdj"] = np.where(d.IsRepeatedGuest == 1, d.PreviousCancellations, 0)
    #If IsRepeatedGuest == 1: keep d.PreviousCancellations as-is.
    #If IsRepeatedGuest != 1: replace PreviousCancellations with 0 instead of keeping the suspicious PreviousCancellations value.
    d["TotalNights"] = d.StaysInWeekendNights + d.StaysInWeekNights
    d["TotalGuests"] = d.Adults + d.Children + d.Babies
    d["HasKids"] = ((d.Children + d.Babies) > 0).astype(int)
    d["WeekendNightRatio"] = np.where(d.TotalNights > 0, d.StaysInWeekendNights / d.TotalNights.replace(0, 1), 0.0) #the replace is to prevent the division by zero
    d["ArrivalMonth"] = d.ArrivalDate.dt.month_name()
    d["ArrivalDOW"] = d.ArrivalDate.dt.day_name()
    d["ArrivalWeekOfYear"] = d.ArrivalDate.dt.isocalendar().week.astype(int)
    # cyclical encodings of the REAL arrival date (ArrivalDateWeekNumber is unreliable, see leakage register):
    # December sits next to January and ISO week 53 next to week 1. Fixed formulas -> nothing learned from data.
    month = d.ArrivalDate.dt.month
    d["MonthSin"], d["MonthCos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    d["WeekSin"], d["WeekCos"] = np.sin(2 * np.pi * d.ArrivalWeekOfYear / 53), np.cos(2 * np.pi * d.ArrivalWeekOfYear / 53)
    d["BookingDate"] = d.ArrivalDate - pd.to_timedelta(d.LeadTime, unit="D")
    # helpers used ONLY by the leakage audit (never model features)
    # d["RoomMismatch"] = (d.ReservedRoomType != d.AssignedRoomType).astype(int)
    # d["StatusDaysFromArrival"] = (d.StatusDate - d.ArrivalDate).dt.days
    return d


def assert_no_forbidden(cfg, task, columns, allow_temporal=False):
    """Build-time leakage guard. Refuses any feature (or derived feature built from a source column) that the leakage
    register marks as `exclude` / `target` for this task. `allow_temporal=True` (only the `borderline` ablation variant)
    tolerates risk == 'temporal' columns; direct and indirect leakers are refused in every case."""
    derived = cfg["derived_features"]
    banned = set()
    for r in cfg["leakage_register"]:
        if r.get(task) in ("exclude", "target") and (r["risk"] in ("direct", "indirect") or not allow_temporal):
            banned.add(r["column"])
    bad = sorted({c for c in columns if c in banned or banned & set(derived.get(c, []))})
    if cfg["tasks"][task].get("target") in columns:
        bad = sorted(set(bad) | {cfg["tasks"][task]["target"]})
    if bad:
        raise ValueError(f"Leakage guard: forbidden feature(s) {bad} requested for task '{task}'")


def feature_lists(cfg, task, variant="default"):
    """(numeric, categorical) feature names for a task. `variant` in {default, strict, borderline} (config: feature_variants).
    Every call passes the leakage guard, so a forbidden column can never reach a pipeline through this function."""
    t = cfg["tasks"][task]
    num, cat = list(t["numeric"]), list(t["categorical"])
    if variant != "default":
        v = cfg["feature_variants"][task][variant]
        drop = set(v.get("drop", []))
        num = [c for c in num if c not in drop] + [c for c in v.get("add_numeric", []) if c not in num]
        cat = [c for c in cat if c not in drop] + [c for c in v.get("add_categorical", []) if c not in cat]
    assert_no_forbidden(cfg, task, num + cat, allow_temporal=(variant == "borderline"))
    return num, cat


def task_frame(d, cfg, task):
    """Task-specific row filter. For regression, ADR == 0 outside 'Complementary' means a missing price."""
    if task == "regression" and cfg["tasks"]["regression"].get("drop_non_complementary_zero_adr", False):
        return d[~((d.ADR == 0) & (d.MarketSegment != "Complementary"))].reset_index(drop=True)
    return d


def used_source_columns(cfg):
    """All source columns that feed at least one feature of any task (directly or through a derived feature)."""
    derived = cfg["derived_features"]
    used = set()
    for task in ("classification", "regression", "clustering"):
        num, cat = feature_lists(cfg, task)
        for f in num + cat:
            used.update(derived.get(f, [f]))
        #if f is a key in cfg["derived_features"], derived.get(f, [f]) returns the list of raw source columns needed to compute f.
        # For example, "TotalNights" maps to ["StaysInWeekendNights", "StaysInWeekNights"].
        # If f is not in derived_features, derived.get(f, [f]) returns [f], meaning f itself is treated as a direct column name.
        # used.update(...) adds those column names into a Python set so duplicates across tasks or features are automatically merged.
    for task in ("classification", "regression"):
        used.add(cfg["tasks"][task]["target"])
    return used
