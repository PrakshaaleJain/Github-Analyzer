import pandas as pd
from llm_client import LocalLLM
from prompts import DOC_QUALITY_PROMPT
from tqdm import tqdm
import numpy as np

repos = pd.read_parquet("data/processed/repos_featured.parquet")

llm = LocalLLM("llama3.1")

scores = []

for idx, (_, row) in enumerate(tqdm(repos.iterrows(), total=len(repos))):

    readme = row["readme_trimmed"][:4000]  # safe cap

    prompt = DOC_QUALITY_PROMPT.format(
        readme=readme
    )

    result, latency = llm.generate_json(prompt)

    # Debug: Print first result to see what's happening
    if idx == 0:
        print(f"\n\nFirst LLM result: {result}\n\n")

    if "error" in result:
        print(f"Skipping repo {row['repo_name']} due to error: {result.get('error', 'unknown')}")
        continue

    result["repo"] = row["repo_name"]
    result["latency"] = latency

    scores.append(result)

doc_df = pd.DataFrame(scores)

# Debug: Print what we actually got
print(f"\nDataFrame columns: {doc_df.columns.tolist()}")
print(f"\nFirst result sample:\n{doc_df.head(1)}")

dimensions = [
    "structure",
    "installation",
    "examples",
    "clarity",
    "completeness"
]

available_dimensions = [d for d in dimensions if d in doc_df.columns]
print(f"\nAvailable dimensions: {available_dimensions}")

if available_dimensions:
    doc_df["llm_doc_score"] = doc_df[available_dimensions].mean(axis=1)
else:
    print("WARNING: No dimension columns found. Setting llm_doc_score to 0")
    doc_df["llm_doc_score"] = 0

repos_small = repos[[
    "repo_name",
    "readme_length",
    "stars",
    "size_kb"
]]

doc_df = doc_df.merge(
    repos_small,
    left_on="repo",
    right_on="repo_name"
)

# Normalize README length
doc_df["length_score"] = np.log1p(
    doc_df["readme_length"]
)

doc_df["final_doc_score"] = (
    0.7 * doc_df["llm_doc_score"] +
    0.3 * doc_df["length_score"]
)

doc_df.to_parquet(
    "data/processed/doc_scores.parquet",
    index=False
)

print("Documentation scoring complete.")
