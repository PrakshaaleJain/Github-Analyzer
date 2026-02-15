import pandas as pd
import re
import numpy as np

files = pd.read_parquet("data/processed/repo_files.parquet")
snake_case = re.compile(r'^[a-z]+(_[a-z0-9]+)*\.[a-z]+$')
camel_case = re.compile(r'^[a-z]+([A-Z][a-z0-9]+)+\.[a-z]+$')
kebab_case = re.compile(r'^[a-z]+(-[a-z0-9]+)+\.[a-z]+$')

def detect_style(name):
    if snake_case.match(name):
        return "snake_case"
    elif camel_case.match(name):
        return "camelCase"
    elif kebab_case.match(name):
        return "kebab-case"
    else:
        return "other"

files["style"] = files["file_name"].apply(detect_style)
files["name_length"] = files["file_name"].apply(len)

style_dist = (
    files.groupby(["repo", "style"])
    .size()
    .unstack(fill_value=0)
)

style_dist["total_files"] = style_dist.sum(axis=1)

for col in ["snake_case", "camelCase", "kebab-case", "other"]:
    if col not in style_dist:
        style_dist[col] = 0

style_dist["snake_ratio"] = style_dist["snake_case"] / style_dist["total_files"]

def consistency(row):
    styles = [
        row["snake_case"],
        row["camelCase"],
        row["kebab-case"]
    ]
    return max(styles) / row["total_files"]

style_dist["consistency_score"] = style_dist.apply(consistency, axis=1)
length_stats = (
    files.groupby("repo")["name_length"]
    .mean()
    .rename("avg_name_length")
)

final = style_dist.merge(
    length_stats,
    left_index=True,
    right_index=True
)

final["naming_score"] = (
    0.6 * final["consistency_score"]
    + 0.4 * (1 / (1 + np.exp(final["avg_name_length"] - 18)))
)

final.reset_index(inplace=True)

final.to_parquet(
    "data/processed/naming_scores.parquet",
    index=False
)

print("Naming analysis complete.")
