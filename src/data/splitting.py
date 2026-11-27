"""Chronological train / validation / test split with a LOCKED test set (Milestone 1 integrity rule)."""
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    _test: pd.DataFrame
    test_locked: bool = True

    @property
    def test(self):
        if self.test_locked:
            raise PermissionError(
                "The final test set is locked. Milestone 1 must not use it: all model/preprocessing "
                "decisions are made on train (cross-validation) and validation only. "
                "Set split.test_locked: false in config.yaml for the single final evaluation in Milestone 2.")
        return self._test

    def sizes(self):
        return {"train": len(self.train), "val": len(self.val), "test": len(self._test)}


def make_splits(frame, cfg):
    val_start = pd.Timestamp(cfg["split"]["val_start"])
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    train = frame[frame.ArrivalDate < val_start]
    val = frame[(frame.ArrivalDate >= val_start) & (frame.ArrivalDate < test_start)]
    test = frame[frame.ArrivalDate >= test_start]
    return Splits(train, val, test, bool(cfg["split"]["test_locked"]))


def cv_splitter(cfg):
    """Expanding-window CV: always fit on the past, validate on the next block. The frame must be date-sorted."""
    return TimeSeriesSplit(n_splits=cfg["split"]["cv_folds"])
