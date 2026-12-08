# Import standard library packages.
from argparse import ArgumentParser
from pathlib import Path

# Import local packages.
from src.cue_task import sweep


def main(args) -> None:
    data = sweep(
        kinds=args.agents,
        pre_trials_list=args.pre_trials,
        initial_values=args.initial_values,
        learning_rate=args.learning_rate,
        bias=args.bias,
        test_trials=args.test_trials,
        threshold=args.threshold,
    )
    out = Path("results/data/cue_task")
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "baseline.csv", index=False)

    table = data.pivot_table(
        index=["agent", "initial_value", "pre_trials"],
        columns="group",
        values="trials_to_criterion",
        dropna=False,
    )
    print(table.to_string())
    print(f"\nSaved to {out / 'baseline.csv'}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-a", "--agents", nargs="+", default=["tabular", "linear"])
    parser.add_argument(
        "-p", "--pre-trials", nargs="+", type=int, default=[0, 10, 100, 1000]
    )
    parser.add_argument(
        "-i", "--initial-values", nargs="+", type=float, default=[0.0, 0.5]
    )
    parser.add_argument("-lr", "--learning-rate", type=float, default=0.1)
    parser.add_argument("-t", "--threshold", type=float, default=0.9)
    parser.add_argument("--test-trials", type=int, default=200)
    parser.add_argument("-b", "--bias", action="store_true")
    main(parser.parse_args())
