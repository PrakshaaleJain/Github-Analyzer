import pandas as pd
import numpy as np
import os
from sklearn.cluster import KMeans

repos = pd.read_parquet("data/processed/repos_clustered.parquet")

# Safety check
if repos.empty:
    raise ValueError("Repository dataset is empty!")


repos["created_at"] = pd.to_datetime(repos["created_at"])
repos["year"] = repos["created_at"].dt.year

year_features = repos.groupby("year").agg({
    "repo_name": "count",        # output volume
    "stars": "mean",             # repo quality proxy
    "size_kb": "mean",           # project depth
    "language_entropy": "mean"   # specialization proxy
}).rename(columns={
    "repo_name": "repo_count",
    "stars": "avg_stars",
    "size_kb": "avg_size_kb",
    "language_entropy": "avg_entropy"
}).fillna(0)

year_features.reset_index(inplace=True)

print("\nYearly Feature Table:\n")
print(year_features)
# If fewer than 3 years exist, reduce clusters
n_clusters = min(3, len(year_features))

kmeans = KMeans(n_clusters=n_clusters, random_state=42)
year_features["phase_id"] = kmeans.fit_predict(
    year_features.drop(columns=["year"])
)
year_features = year_features.sort_values("year")

os.makedirs("data/processed", exist_ok=True)
year_features.to_parquet(
    "data/processed/year_features.parquet",
    index=False
)

print("\nSaved yearly features.")

phase_summary = []

for phase in sorted(year_features["phase_id"].unique()):

    subset = year_features[year_features["phase_id"] == phase]

    years = f"{subset['year'].min()}–{subset['year'].max()}"

    summary = {
        "phase": int(phase),
        "years": years,
        "avg_repos_per_year": round(subset["repo_count"].mean(), 2),
        "avg_stars": round(subset["avg_stars"].mean(), 2),
        "avg_repo_size_kb": round(subset["avg_size_kb"].mean(), 2),
        "avg_language_entropy": round(subset["avg_entropy"].mean(), 2)
    }

    phase_summary.append(summary)

phase_df = pd.DataFrame(phase_summary)

phase_df.to_parquet(
    "data/processed/career_phases.parquet",
    index=False
)

print("\nSaved career phase summaries.")
print("\nPhase Summary:\n", phase_df)

evidence_blocks = []

for _, row in phase_df.iterrows():

    block = f"""
Phase {row['phase']} ({row['years']}):
- Avg repos/year: {row['avg_repos_per_year']}
- Avg stars: {row['avg_stars']}
- Avg repo size (KB): {row['avg_repo_size_kb']}
- Language entropy: {row['avg_language_entropy']}
"""

    evidence_blocks.append(block.strip())

evidence_text = "\n".join(evidence_blocks)

with open("data/processed/career_evidence.txt", "w") as f:
    f.write(evidence_text)

print("\nSaved LLM evidence file.")
