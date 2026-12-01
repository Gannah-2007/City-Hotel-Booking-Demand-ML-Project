"""Builds reports/milestone1_progress_report.md from the template by inserting the result tables and figures that the
pipeline wrote to outputs/. Numbers in tables therefore always match the code's output."""
import re

import pandas as pd

from src.common import ROOT


def _table(name, cols=None):
    path = ROOT / "outputs" / "tables" / f"{name}.csv"
    df = pd.read_csv(path)
    if df.columns[0].startswith("Unnamed"):
        df = df.rename(columns={df.columns[0]: ""})
    if cols:
        df = df[[c.strip() for c in cols.split(",")]]
    df = df.fillna("")
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: f"{v:,.3f}" if abs(v) < 1000 and v != int(v) else f"{v:,.0f}" if v == int(v) else f"{v:,.1f}")
    return df.to_markdown(index=False)


def build_report():
    tpl = (ROOT / "reports" / "milestone1_report.template.md").read_text(encoding="utf-8")
    tpl = re.sub(r"\{\{table:([a-z0-9_]+)(?:\|([^}]*))?\}\}", lambda m: _table(m.group(1), m.group(2)), tpl)
    tpl = re.sub(r"\{\{fig:([a-z0-9_]+)\|([^}]*)\}\}",
                 lambda m: f"![{m.group(2)}](../outputs/figures/{m.group(1)}.png)\n\n*{m.group(2)}*", tpl)
    out = ROOT / "reports" / "milestone1_progress_report.md"
    out.write_text(tpl, encoding="utf-8")
    return out
