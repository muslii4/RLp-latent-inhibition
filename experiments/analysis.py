from pathlib import Path

import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import ttest_rel, t
import numpy as np

path = Path("results/data/20261208-124316/curves.csv")
data = pd.read_csv(path)

rows = []

for (condition, exposure, seed), group in data.groupby(
    ["condition", "exposure_steps", "seed"]
):
    group = group.sort_values("training_steps")

    x = group["training_steps"].to_numpy()
    y = group["success_rate"].to_numpy()

    auc = trapezoid(y, x) / (x[-1] - x[0])

    rows.append({
        "condition": condition,
        "exposure_steps": exposure,
        "seed": seed,
        "auc": auc,
    })

results = pd.DataFrame(rows)

print(
    results.groupby(["exposure_steps", "condition"])["auc"]
    .agg(["mean", "std", "count"])
)

results.to_csv(path.parent / "auc.csv", index=False)

paired = results[
    results["exposure_steps"] == 50000
].pivot(index="seed", columns="condition", values="auc")

difference = (
    paired["no_key_exposed"] - paired["key_exposed"]
).dropna()

mean = difference.mean()
sem = difference.sem()
ci = t.interval(
    0.95, len(difference) - 1, loc=mean, scale=sem
)

stat, p = ttest_rel(
    paired["no_key_exposed"],
    paired["key_exposed"],
    nan_policy="omit",
)

print("Mean difference:", mean)
print("95% CI:", ci)
print("p-value:", p)