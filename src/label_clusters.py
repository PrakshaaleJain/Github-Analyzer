import pandas as pd
from llm_client import LocalLLM
from prompts import CLUSTER_LABEL_PROMPT

df = pd.read_parquet("data/processed/repos_clustered.parquet")

llm = LocalLLM("llama3.1")

cluster_labels = {}

for cluster_id in df["cluster"].unique():

    repos = df[df["cluster"] == cluster_id]["description"].tolist()[:10]

    context = "\n".join(repos)

    prompt = CLUSTER_LABEL_PROMPT.format(repos=context)

    label, _ = llm.generate(prompt)

    cluster_labels[cluster_id] = label.strip()

df["cluster_label"] = df["cluster"].map(cluster_labels)
df.to_parquet("data/processed/repos_clustered.parquet", index=False)
print(cluster_labels)
