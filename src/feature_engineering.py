import pandas as pd
import numpy as np

df = pd.read_parquet("data/processed/repos_clean.parquet")

def language_entropy(lang_dict):
    if not lang_dict or not isinstance(lang_dict, dict):
        return 0
    
    # Filter out None values
    valid_values = [v for v in lang_dict.values() if v is not None and v > 0]
    if not valid_values:
        return 0
    
    values = np.array(valid_values)
    probs = values / values.sum()
    
    return -(probs * np.log2(probs)).sum()

df["language_entropy"] = df["languages"].apply(language_entropy)


df["activity_score"] = df["stars"] / (df["repo_age_days"] + 1)
df["documentation_score_proxy"] = (
    df["readme_length"] / df["size_kb"]
)

df.to_parquet("data/processed/repos_featured.parquet", index=False)
print("Feature engineered dataset saved.")
