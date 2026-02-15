import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_parquet("data/processed/repos_featured.parquet")
embeddings = np.load("data/processed/repo_embeddings.npy")

scores = {}

for k in range(2, 8):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(embeddings)
    score = silhouette_score(embeddings, labels)
    scores[k] = score

best_k = max(scores, key=scores.get)

print("Best cluster count:", best_k)

kmeans = KMeans(n_clusters=best_k, random_state=42)
df["cluster"] = kmeans.fit_predict(embeddings)

df.to_parquet("data/processed/repos_clustered.parquet", index=False)
