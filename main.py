"""CSE382 City Hotel (H2) project - command line interface.

  python main.py verify                              # load H2.csv and verify the schema
  python main.py analyze                             # data understanding + EDA tables and figures
  python main.py audit [--quick]                     # automated leakage audit (all three tasks)
  python main.py train --task regression --model all
  python main.py train --task classification --model hist_gradient_boosting
  python main.py dimred --task all [--include-svm] [--quick]   # PCA / LDA experiments (with vs without, choice of k)
  python main.py tune --task classification --model svm   # tune a model (add --quick for a 10-second smoke test)
  python main.py tune --task regression --model svm --compare   # GridSearchCV vs RandomizedSearchCV vs Optuna, equal budget
  python main.py tune --task classification --model decision_tree   # Optuna tuning of the decision tree (add --quick for a smoke test)
  python main.py cluster --algorithm kmeans
  python main.py cluster --algorithm kmeans --tuned   # Optuna-tuned K-Means (internal criteria only)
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
from src.clustering.birch import run_birch
from src.tuning.birch_tuning import tune_birch
from src.tuning.CatBoostRegressor_tuning import tune_catboost
from src.tuning.XGBoostClassifier_tuning import tune_xgboost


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

def cmd_tune(ctx, cfg, args):
    if args.compare:
        if args.model != "svm":
            sys.exit("--compare is implemented for the svm model only")

        from src.tuning.optimizer_comparison import compare_svm_optimisers
        compare_svm_optimisers(
            args.task, ctx, cfg, quick=args.quick, full=args.full
        )
        return

    if args.model == "svm":
        from src.tuning.svm_tuning import tune_svm
        tune_svm(args.task, ctx, cfg, quick=args.quick)

    elif args.model == "logistic_regression":
        if args.task != "classification":
            sys.exit("Logistic Regression is only available for classification.")

        from src.tuning.logistic_regression_tuning import tune_logistic_regression
        tune_logistic_regression(args.task, ctx, cfg, quick=args.quick)

    elif args.model == "xgboost_regressor":
        if args.task != "regression":
            sys.exit("xgboost_regressor is only available for regression.")

        from src.tuning.xgboost_tuning import tune_xgboost as tune_xgboost_regressor
        tune_xgboost_regressor(ctx, cfg)

    elif args.model == "catboost":
        if args.task != "regression":
            sys.exit("CatBoost is only available for regression.")

        from src.data.splitting import cv_splitter
        from src.features.builders import feature_lists

        num, cat = feature_lists(cfg, args.task)
        split = ctx.splits[args.task]
        target = cfg["tasks"][args.task]["target"]
        X_train = split.train[num + cat]
        y_train = split.train[target]

        tune_catboost(
            X_train, y_train, cat, cv_splitter(cfg),
            cfg["project"]["seed"], quick=args.quick
        )

    elif args.model == "xgboost":
        if args.task != "classification":
            sys.exit("xgboost is only available for classification.")

        from src.data.splitting import cv_splitter
        from src.features.builders import feature_lists
        from src.evaluation.runner import build_pipeline

        num, cat = feature_lists(cfg, args.task)
        split = ctx.splits[args.task]
        target = cfg["tasks"][args.task]["target"]
        X_train = split.train[num + cat]
        y_train = split.train[target]
        pipeline = build_pipeline(args.task, "xgboost", cfg)

        tune_xgboost(
            pipeline, X_train, y_train, cv_splitter(cfg),
            cfg["project"]["seed"], quick=args.quick
        )

    elif args.model == "decision_tree":
        from src.tuning.Dtree_tuning import tune_tree_classifier, tune_tree_regressor

        fn = tune_tree_classifier if args.task == "classification" else tune_tree_regressor
        fn(ctx, cfg, quick=args.quick)

    else:
        sys.exit(
            "Available tuners: svm, logistic_regression, "
            "xgboost_regressor, catboost, xgboost, decision_tree"
        )


def cmd_dimred(ctx, cfg, args):
    from src.evaluation.dimred_experiments import run_dimred
    tasks = ["classification", "regression"] if args.task == "all" else [args.task]
    for task in tasks:
        run_dimred(task, ctx, cfg, quick=args.quick, include_svm=args.include_svm)


def cmd_cluster(ctx, cfg, args):
    if args.algorithm == "gmm":
        if args.tune:
            from src.tuning.gmm_tuning import tune_gmm
            tune_gmm(ctx, cfg)
        else:
            from src.clustering.gmm import run_gmm_baseline
            run_gmm_baseline(ctx, cfg)
        return
    if args.algorithm == "kmeans":

        base, sweep, profile = run_kmeans(ctx, cfg)
        print(base.round(3).to_string(index=False));
        print(sweep.round(3).to_string(index=False))

    elif args.algorithm == "birch":

        if args.tune:
            results, best_model = tune_birch(ctx, cfg)
            print("\nBIRCH tuning results:")
            print(results.head(10).round(3).to_string(index=False))

        else:
            base, cluster_sizes, profile = run_birch(ctx, cfg)

            print("\nBIRCH baseline results:")
            print(base.round(3).to_string(index=False))
            

            print("\nCluster sizes:")
            print(cluster_sizes.to_string(index=False))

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
    sub.add_parser("verify"); sub.add_parser("analyze"); sub.add_parser("ablate"); sub.add_parser("seasonal")
    sub.add_parser("milestone1"); sub.add_parser("report")
    a = sub.add_parser("audit"); a.add_argument("--quick", action="store_true", help="skip the slower scans / experiments")
    t = sub.add_parser("train"); t.add_argument("--task", required=True, choices=["regression", "classification"])
    t.add_argument("--model", default="all")
    tu = sub.add_parser("tune")
    tu.add_argument("--task", required=True, choices=["regression", "classification"])
    tu.add_argument("--model", default="svm")
    tu.add_argument("--quick", action="store_true", help="3,000 rows, 3 settings: a smoke test of the whole tuning code path")
    tu.add_argument("--compare", action="store_true", help="compare GridSearchCV, RandomizedSearchCV and Optuna at an equal budget")
    tu.add_argument("--full", action="store_true", help="with --compare: refit each best setting on the FULL training set (slower)")
    d = sub.add_parser("dimred")
    d.add_argument("--task", default="all", choices=["all", "regression", "classification"])
    d.add_argument("--quick", action="store_true", help="4,000 rows, 3 candidate k, one model: a smoke test")
    d.add_argument("--include-svm", action="store_true", help="also compare the SVM (slow)")
    c = sub.add_parser("cluster")
    c.add_argument("--algorithm", choices=["kmeans", "birch", "gmm"], default="kmeans")
    c.add_argument("--tune", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    t0 = time.perf_counter()
    ctx = build_context(cfg)
    {"verify": cmd_verify, "analyze": cmd_analyze, "audit": cmd_audit, "train": cmd_train,
     "tune": cmd_tune, "dimred": cmd_dimred, "cluster": cmd_cluster, "ablate": cmd_ablate,
     "seasonal": cmd_seasonal, "milestone1": cmd_milestone1, "report": cmd_report}[args.command](ctx, cfg, args)
    print(f"\n[done in {time.perf_counter() - t0:.0f}s]")


if __name__ == "__main__":
    main()