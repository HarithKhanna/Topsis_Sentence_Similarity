# TOPSIS for Sentence Similarity Model Selection

This project applies TOPSIS to identify the best pre-trained sentence similarity model.

## Models
- all-MiniLM-L6-v2
- all-mpnet-base-v2
- paraphrase-MiniLM-L12-v2
- distilbert-base-nli-stsb-mean-tokens

## Criteria
Similarity (Benefit)  
Latency (Cost)  
Model Size (Cost)  
Memory Usage (Cost)  

Weights: [0.4, 0.2, 0.2, 0.2]

## Methodology
1. Generate embeddings using SentenceTransformers.
2. Compute cosine similarity.
3. Average similarity per model.
4. Normalize matrix.
5. Apply weights.
6. Calculate ideal best/worst.
7. Compute TOPSIS scores.
8. Rank models.

## Results
Final rankings: `results/final_ranking.csv`  
Graph: `plots/topsis_scores.png`

## Run
```bash
python src/main.py
