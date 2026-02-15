import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np

df = pd.read_parquet("data/processed/repos_featured.parquet")

model = SentenceTransformer('all-MiniLM-L6-v2')

texts = df["llm_context"].tolist()

embeddings = model.encode(
    texts,
    show_progress_bar=True
)

np.save("data/processed/repo_embeddings.npy", embeddings)
print("Embeddings saved.")
