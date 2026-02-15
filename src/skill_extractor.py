import pandas as pd
from llm_client import LocalLLM
from prompts import SKILL_EXTRACTION_PROMPT
from tqdm import tqdm

df = pd.read_parquet("data/processed/repos_featured.parquet")

llama = LocalLLM("llama3.1")
mistral = LocalLLM("mistral")

results = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    prompt = SKILL_EXTRACTION_PROMPT.format(
        context=row["llm_context"]
    )

    llama_out, llama_latency = llama.generate_json(prompt)
    mistral_out, mistral_latency = mistral.generate_json(prompt)

    results.append({
        "repo": row["repo_name"],
        "llama_skills": llama_out,
        "mistral_skills": mistral_out,
        "llama_latency": llama_latency,
        "mistral_latency": mistral_latency
    })

skills_df = pd.DataFrame(results)
skills_df.to_parquet("data/processed/skills.parquet", index=False)
