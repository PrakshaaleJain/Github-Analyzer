import os
from github import Github
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

TOKEN = os.getenv("GITHUB_API_TOKEN")
USERNAME = os.getenv("GITHUB_USERNAME")

g = Github(TOKEN)
user = g.get_user(USERNAME)

repos_data = []

print("Collecting repository data...")

for repo in tqdm(user.get_repos()):
    if repo.fork:
        continue
    try:
        readme = repo.get_readme().decoded_content.decode()
    except:
        readme = ""

    try:
        languages = repo.get_languages()
    except:
        languages = {}

    repos_data.append({
        "repo_name": repo.name,
        "description": repo.description or "",
        "readme": readme,
        "languages": languages,
        "stars": repo.stargazers_count,
        "forks": repo.forks_count,
        "created_at": repo.created_at,
        "updated_at": repo.updated_at,
        "size_kb": repo.size
    })

df = pd.DataFrame(repos_data)

os.makedirs("data/raw", exist_ok=True)
df.to_parquet("data/raw/repos.parquet", index=False)

print(f"Saved {len(df)} repositories.")
