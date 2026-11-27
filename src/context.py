"""Builds every dataset object once, in a fixed order, so all modules share exactly the same data."""
from dataclasses import dataclass, field

import pandas as pd

from src.data.loader import apply_row_rules, clean, load_raw, verify_schema
from src.data.splitting import make_splits
from src.common import ROOT
from src.features.builders import add_features, task_frame


@dataclass
class Context:
    cfg: dict
    raw: pd.DataFrame
    schema_report: dict
    df: pd.DataFrame            # cleaned (padding / NULL fixed), duplicates flagged, all 79,330 rows
    source_cols: list
    full: pd.DataFrame          # df + derived features (still all rows)
    d: pd.DataFrame             # after the target-independent row rules, sorted by ArrivalDate
    row_log: pd.DataFrame
    frames: dict = field(default_factory=dict)    # task -> task-specific frame
    splits: dict = field(default_factory=dict)    # task -> Splits


def build_context(cfg):
    raw = load_raw(ROOT / cfg["paths"]["raw_data"])
    schema = verify_schema(raw, cfg)
    df, source_cols = clean(raw)
    full = add_features(df)
    d, row_log = apply_row_rules(full, cfg)
    ctx = Context(cfg, raw, schema, df, source_cols, full, d, row_log)
    for task in ("classification", "regression"):
        ctx.frames[task] = task_frame(d, cfg, task)
        ctx.splits[task] = make_splits(ctx.frames[task], cfg)
    return ctx
