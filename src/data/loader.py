"""Loading, verifying and cleaning H2.csv.

Only STATELESS operations happen here (nothing is learned from the data), so they
cannot leak information between train / validation / test.
"""
import numpy as np
import pandas as pd

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

# The 31 original labels
SOURCE_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ReservedRoomType", "AssignedRoomType", "BookingChanges", "DepositType",
    "Agent", "Company", "DaysInWaitingList", "CustomerType", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests", "ReservationStatus", "ReservationStatusDate",
]


def load_raw(path):
    """Untouched file, exactly as distributed (kept for 'before vs after' evidence)."""
    return pd.read_csv(path)


def verify_schema(raw, cfg):
    """Check the file is H2 (City Hotel): schema, size, and the documented arrival range."""
    missing = sorted(set(SOURCE_COLUMNS) - set(raw.columns))
    extra = sorted(set(raw.columns) - set(SOURCE_COLUMNS))
    report = {
        "rows": len(raw),
        "columns": raw.shape[1],
        "rows_match_expected": len(raw) == cfg["data"]["expected_rows"],
        "columns_match_expected": raw.shape[1] == cfg["data"]["expected_columns"],
        "missing_source_columns": missing,
        "unexpected_columns": extra,
        "column_order_matches_spec": list(raw.columns) == SOURCE_COLUMNS,
    }
    if missing or extra:
        raise ValueError(f"H2.csv does not match the 31-variable H2 schema: missing={missing}, extra={extra}")
    return report


def _parse_status_date(s):
    """The mirror linked in the spec stores ISO dates (2015-07-03); other copies of H2.csv use m/d/Y (7/3/2015).
    Try the ISO layout first, then month-first; refuse to guess if neither parses every row."""
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            continue
    raise ValueError("ReservationStatusDate is neither ISO (%Y-%m-%d) nor month-first (%m/%d/%Y) in every row")


def clean(raw):
    """Strip padding, turn 'NULL' into NaN, build real dates, flag exact duplicates."""
    df = raw.copy()
    source_cols = list(df.columns)
    for c in [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]:
        df[c] = df[c].str.strip()                      # e.g. 'BB       ' -> 'BB'
    df = df.replace({"NULL": np.nan})                  # 'NULL' is a missing-value marker (padded in Agent / Company)
    #it must strip before converting to nulls as if the value is "    null" it will not catch it to be converted to real null
    month_no = {m: i + 1 for i, m in enumerate(MONTHS)}
    df["ArrivalDate"] = pd.to_datetime(dict(year=df.ArrivalDateYear,
                                            month=df.ArrivalDateMonth.map(month_no),#convert month names to numbers
                                            day=df.ArrivalDateDayOfMonth))
    df["StatusDate"] = _parse_status_date(df.ReservationStatusDate)
    #ReservationStatusDate, which the CSV stores as plain text ('2015-07-03'), and creates a new column StatusDate holding real dates. A text value can't be subtracted or compared as a date, while a real date can
    df["is_duplicate"] = df.duplicated(subset=source_cols, keep="first")   # flag only; removal is a logged row rule
    return df, source_cols


def apply_row_rules(full, cfg):
    """Target-independent validity rules, applied once to all data, with a log of the row counts."""
    d = full
    log = [("start", len(d))]
    #full is the cleaned table. It already contains the derived columns TotalGuests and TotalNights
    #log is a list that records (rule description, rows remaining)
    if cfg["data"]["drop_exact_duplicates"]:
        d = d[~d.is_duplicate]
        log.append(("drop exact duplicates (all 31 source columns identical)", len(d)))

    if cfg["data"]["drop_zero_guest_rows"]:
        d = d[d.TotalGuests > 0]
        log.append(("drop bookings with zero guests", len(d)))

    if cfg["data"].get("drop_zero_night_rows", False):
        d = d[d.TotalNights > 0]
        log.append(("drop bookings with zero nights (administrative records)", len(d)))

    d = d[d.ADR <= cfg["data"]["max_adr"]]
    log.append((f"drop ADR > {cfg['data']['max_adr']} (entry error)", len(d)))

    d = d.sort_values("ArrivalDate", kind="stable").reset_index(drop=True)
    #puts the rows in date order. The temporal split and the time-based cross-validation both assume that the rows are in time order.
    return d, pd.DataFrame(log, columns=["step", "rows_remaining"])
