import pandas as pd

skills_df = pd.read_parquet("data/processed/skills.parquet")

rows = []

for _, row in skills_df.iterrows():

    repo = row["repo"]

    llama = row["llama_skills"]
    if isinstance(llama, dict) and "skills" in llama:
        for skill in llama["skills"]:
            rows.append({
                "repo": repo,
                "model": "llama3.1",
                "skill": skill.lower()
            })

    mistral = row["mistral_skills"]
    if isinstance(mistral, dict) and "skills" in mistral:
        for skill in mistral["skills"]:
            rows.append({
                "repo": repo,
                "model": "mistral",
                "skill": skill.lower()
            })

skill_long = pd.DataFrame(rows)

skill_long.to_parquet(
    "data/processed/skill_long.parquet",
    index=False
)

print("Skill dataset created.")
