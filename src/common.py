"""Shared helpers: config loading, seeding, output paths, saving tables/figures."""
import random
from pathlib import Path

import matplotlib
#this file is what turns config.yaml into the cfg dictionary that every other file uses.
#It holds the small helpers every other file reuses, so that loading the config and saving outputs are written once.

matplotlib.use("Agg")                      # headless backend: figures are saved to disk
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
#.parents[0] is the src folder and .parents[1] is hotel_ml_project, the project root.

def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
        #yaml.safe_load turns the YAML text into a Python dictionary
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def _dir(cfg, key, sub=None):
    p = ROOT / cfg["paths"][key] / (sub or "")
    p.mkdir(parents=True, exist_ok=True)
    return p


def artifacts_dir(cfg):
    return _dir(cfg, "artifacts")


def save_table(df, cfg, name, index=True):
    path = _dir(cfg, "outputs", "tables") / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


def save_fig(fig, cfg, name):
    path = _dir(cfg, "outputs", "figures") / f"{name}.png"
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
