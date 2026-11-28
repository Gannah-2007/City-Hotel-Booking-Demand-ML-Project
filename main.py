"""CSE382 City Hotel (H2) project - command line interface (Milestone 1 commands).

  python main.py verify                              # load H2.csv and verify the schema
  python main.py analyze                             # data understanding + EDA tables and figures
  python main.py audit [--quick]                     # automated leakage audit (all three tasks)
  python main.py train --task regression --model all
  python main.py train --task classification --model hist_gradient_boosting
  python main.py cluster --algorithm kmeans
  python main.py seasonal                            # per-month validation scores + seasonal baselines (season-robustness check)
  python main.py ablate                              # preprocessing / feature-engineering ablation (justifies the defaults)
  python main.py milestone1                          # everything above, in order
  python main.py report                              # rebuild reports/milestone1_progress_report.md from outputs/
"""
import argparse
import sys
import time

import pandas as pd

from src.classification.models import CATALOG as CLS
from src.clustering.kmeans_baseline import run_kmeans
from src.common import load_config, set_seed
from src.context import build_context
from src.eda.analysis import run_eda
from src.evaluation.runner import run_supervised
from src.leakage.audit import run_audit
from src.regression.models import CATALOG as REG

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def cmd_verify(ctx, cfg, args):
    print("Schema report:"); [print(f"  {k}: {v}") for k, v in ctx.schema_report.items()]
    print("\nRow rules:"); print(ctx.row_log.to_string(index=False))
    for task, sp in ctx.splits.items():
        print(f"\nSplit sizes ({task}): {sp.sizes()}  [test locked: {sp.test_locked}]")


def cmd_analyze(ctx, cfg, args):
    run_eda(ctx, cfg)


def cmd_audit(ctx, cfg, args):
    res, _, exps = run_audit(ctx, cfg, quick=args.quick)
    print(res.to_string(index=False))
    for t, e in exps.items():
        print(f"\nLeakage experiments ({t}):\n{e}")
    if (res.result == "FAIL").any():
        sys.exit("LEAKAGE AUDIT FAILED")


def cmd_train(ctx, cfg, args):
    names = [args.model]
    cat = REG if args.task == "regression" else CLS
    if args.model != "all" and args.model not in cat:
        sys.exit(f"unknown model '{args.model}' for {args.task}. Choose from: {', '.join(cat)} or 'all'")
    res, _, _ = run_supervised(args.task, names, ctx, cfg)
    cols = [c for c in res.columns if c.startswith("val_")] + ["model", "fit_time_s"]
    print(res[cols].round(3).to_string(index=False))


def cmd_cluster(ctx, cfg, args):
    if args.algorithm != "kmeans":
        sys.exit("Milestone 1 implements kmeans only; agglomerative / DBSCAN / GMM are planned for Milestone 2.")
    base, sweep, profile = run_kmeans(ctx, cfg)
    print(base.round(3).to_string(index=False)); print(sweep.round(3).to_string(index=False))


def cmd_seasonal(ctx, cfg, args):
    from src.evaluation.seasonal import run_seasonal
    for task, df in run_seasonal(ctx, cfg).items():
        print(f"\nValidation by month ({task}):"); print(df.to_string(index=False))


def cmd_ablate(ctx, cfg, args):
    from src.preprocessing.ablation import run_ablation
    for task, df in run_ablation(ctx, cfg).items():
        print(f"\nAblation ({task}):"); print(df.drop(columns=["n_numeric", "n_categorical"]).to_string(index=False))


def cmd_milestone1(ctx, cfg, args):
    for name, fn in [("verify", cmd_verify), ("analyze", cmd_analyze)]:
        print(f"\n=== {name} ==="); fn(ctx, cfg, args)
    for task in ("regression", "classification"):
        print(f"\n=== train {task} (baselines) ===")
        args.task, args.model = task, "all"; cmd_train(ctx, cfg, args)
    print("\n=== seasonal validation ==="); cmd_seasonal(ctx, cfg, args)
    print("\n=== cluster kmeans ==="); args.algorithm = "kmeans"; cmd_cluster(ctx, cfg, args)
    print("\n=== leakage audit ==="); args.quick = False; cmd_audit(ctx, cfg, args)


def cmd_report(ctx, cfg, args):
    from src.evaluation.report import build_report
    print("written:", build_report())


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="path to an alternative config.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("verify"); sub.add_parser("analyze"); sub.add_parser("ablate"); sub.add_parser("seasonal"); sub.add_parser("milestone1"); sub.add_parser("report")
    a = sub.add_parser("audit"); a.add_argument("--quick", action="store_true", help="skip the slower scans / experiments")
    t = sub.add_parser("train"); t.add_argument("--task", required=True, choices=["regression", "classification"])
    t.add_argument("--model", default="all")
    c = sub.add_parser("cluster"); c.add_argument("--algorithm", default="kmeans")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    t0 = time.perf_counter()
    ctx = build_context(cfg)
    {"verify": cmd_verify, "analyze": cmd_analyze, "audit": cmd_audit, "train": cmd_train,
     "cluster": cmd_cluster, "ablate": cmd_ablate, "seasonal": cmd_seasonal, "milestone1": cmd_milestone1, "report": cmd_report}[args.command](ctx, cfg, args)
    print(f"\n[done in {time.perf_counter() - t0:.0f}s]")


if __name__ == "__main__":
    main()
