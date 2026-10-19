"""Load and verify H2.csv. Column names are mapped one-to-one to the
Section 4 source labels (e.g. is_canceled -> IsCanceled)."""
import re
import urllib.request

import pandas as pd

from src.config import ROOT, load_config

SOURCE_LABELS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType",
    "AssignedRoomType", "BookingChanges", "DepositType", "Agent", "Company",
    "DaysInWaitingList", "CustomerType", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests", "ReservationStatus", "ReservationStatusDate",
]


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


_LABEL_BY_KEY = {_norm(label): label for label in SOURCE_LABELS}


def download_data(cfg=None):
    cfg = cfg or load_config()
    path = ROOT / cfg["data"]["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading H2.csv to {path} ...")
        urllib.request.urlretrieve(cfg["data"]["url"], path)
    return path


def load_h2(cfg=None):
    cfg = cfg or load_config()
    path = download_data(cfg)
    df = pd.read_csv(path)

    # If a combined file is used, keep City Hotel only.
    if "hotel" in df.columns:
        df = df[df["hotel"] == "City Hotel"].drop(columns="hotel")

    mapping = {c: _LABEL_BY_KEY[_norm(c)] for c in df.columns if _norm(c) in _LABEL_BY_KEY}
    df = df.rename(columns=mapping)
    verify_schema(df, cfg)
    return df[SOURCE_LABELS].reset_index(drop=True)


def verify_schema(df, cfg=None):
    cfg = cfg or load_config()
    missing = [c for c in SOURCE_LABELS if c not in df.columns]
    extra = [c for c in df.columns if c not in SOURCE_LABELS]
    if missing or extra:
        raise ValueError(f"Schema mismatch. Missing: {missing}. Unexpected: {extra}")
    if len(df) != cfg["data"]["expected_rows"]:
        raise ValueError(f"Expected {cfg['data']['expected_rows']} rows, got {len(df)}")
    return True
