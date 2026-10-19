"""CLI entry point. Each teammate fills in their own subcommand."""
import argparse

from src.data.loader import load_h2


def cmd_analyze(args):
    df = load_h2()
    print(f"Shape: {df.shape}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nDtypes:")
    print(df.dtypes.to_string())
    print("\nMissing values:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())
    print("\nNumeric summary:")
    print(df.describe().T.to_string())


def not_ready(args):
    print(f"'{args.command}' is not implemented yet.")


def build_parser():
    p = argparse.ArgumentParser(description="CSE382 City Hotel ML project")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("analyze", help="dataset info and EDA summary").set_defaults(func=cmd_analyze)

    for name in ["train", "tune", "evaluate", "predict"]:
        sp = sub.add_parser(name)
        sp.add_argument("--task", choices=["regression", "classification"], required=True)
        sp.add_argument("--model", default="all")
        sp.set_defaults(func=not_ready)

    sp = sub.add_parser("cluster")
    sp.add_argument("--algorithm", default="kmeans")
    sp.set_defaults(func=not_ready)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
