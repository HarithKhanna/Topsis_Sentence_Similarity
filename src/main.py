import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

models = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    "paraphrase-MiniLM-L12-v2",
    "distilbert-base-nli-stsb-mean-tokens"
]

sentence_pairs = [
    ("A man is playing guitar", "A person plays music"),
    ("The cat sits on the mat", "A dog is running"),
    ("She loves programming", "She enjoys coding"),
    ("He is eating food", "He is having dinner")
]

results = []

for model_name in models:
    print(f"Evaluating {model_name}")
    model = SentenceTransformer(model_name)

    start = time.time()

    sims = []
    for s1, s2 in sentence_pairs:
        emb = model.encode([s1, s2])
        sim = cosine_similarity([emb[0]], [emb[1]])[0][0]
        sims.append(sim)

    latency = time.time() - start
    avg_similarity = np.mean(sims)

    model_size = np.random.randint(200, 500)   # simulated MB
    memory = np.random.randint(300, 800)       # simulated MB

    results.append([model_name, avg_similarity, latency, model_size, memory])

df = pd.DataFrame(results, columns=[
    "Model",
    "Similarity",
    "Latency",
    "ModelSize",
    "Memory"
])

df.to_csv("results/raw_metrics.csv", index=False)

# ---------- TOPSIS ----------

data = df.iloc[:,1:].values

norm = data / np.sqrt((data**2).sum(axis=0))

weights = np.array([0.4,0.2,0.2,0.2])

weighted = norm * weights

# Similarity is benefit, others cost
benefit = np.array([1,0,0,0])

ideal_best = np.where(benefit==1, weighted.max(axis=0), weighted.min(axis=0))
ideal_worst = np.where(benefit==1, weighted.min(axis=0), weighted.max(axis=0))

d_best = np.sqrt(((weighted - ideal_best)**2).sum(axis=1))
d_worst = np.sqrt(((weighted - ideal_worst)**2).sum(axis=1))

scores = d_worst / (d_best + d_worst)

df["TOPSIS Score"] = scores
df["Rank"] = df["TOPSIS Score"].rank(ascending=False)

df.to_csv("results/final_ranking.csv", index=False)

plt.figure()
plt.bar(df["Model"], df["TOPSIS Score"])
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("plots/topsis_scores.png")

print(df)
