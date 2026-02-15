import pandas as pd
import os

df = pd.read_parquet("data/raw/repos.parquet")
print("Initial shape:", df.shape)

#CLEANING TEXT
def clean_text(x):
    if not isinstance(x, str):
        return ""
    return x.replace("\n", " ").strip().lower()

df["description"] = df["description"].apply(clean_text)
df["readme"] = df["readme"].apply(clean_text)


# REMOVED SMALL NOISY REPOS
df = df[df["size_kb"] > 10]          
df = df[df["readme"].str.len() > 20] 

print("After filtering:", df.shape)

    
df["created_at"] = pd.to_datetime(df["created_at"]).dt.tz_localize(None)
df["updated_at"] = pd.to_datetime(df["updated_at"]).dt.tz_localize(None)

df["repo_age_days"] = (pd.Timestamp.now() - df["created_at"]).dt.days
df["last_updated_days"] = (pd.Timestamp.now() - df["updated_at"]).dt.days

def primary_language(lang_dict):
    if not lang_dict or not isinstance(lang_dict, dict):
        return "unknown"
    valid_langs = {k: v for k, v in lang_dict.items() if v is not None}
    if not valid_langs:
        return "unknown"
    return max(valid_langs, key=valid_langs.get)

df["primary_language"] = df["languages"].apply(primary_language)
df["language_count"] = df["languages"].apply(lambda x: len(x) if isinstance(x, dict) else 0)
df["readme_length"] = df["readme"].str.len()

MAX_CHARS = 2000

df["readme_trimmed"] = df["readme"].str[:MAX_CHARS]
df["llm_context"] = (
    "repo: " + df["repo_name"] +
    "\ndescription: " + df["description"] +
    "\nprimary_language: " + df["primary_language"] +
    "\nreadme: " + df["readme_trimmed"]
)


os.makedirs("data/processed", exist_ok=True)
df.to_parquet("data/processed/repos_clean.parquet", index=False)

print("Clean dataset saved.")
