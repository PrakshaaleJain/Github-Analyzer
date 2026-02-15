import os
import pandas as pd
from github import Github
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

TOKEN = os.getenv("GITHUB_API_TOKEN")
USERNAME = os.getenv("GITHUB_USERNAME")

g = Github(TOKEN)
user = g.get_user(USERNAME)

repos = pd.read_parquet("data/processed/repos_featured.parquet")

rows = []

print("Extracting file names...")

for repo_name in tqdm(repos["repo_name"]):

    try:
        repo = user.get_repo(repo_name)
        contents = repo.get_contents("")
    except:
        continue

    stack = contents

    while stack:
        file = stack.pop(0)

        try:
            if file.type == "dir":
                stack.extend(repo.get_contents(file.path))
            else:
                rows.append({
                    "repo": repo_name,
                    "file_name": file.name
                })
        except:
            pass

files_df = pd.DataFrame(rows)

os.makedirs("data/processed", exist_ok=True)

files_df.to_parquet(
    "data/processed/repo_files.parquet",
    index=False
)

print("File extraction complete.")
