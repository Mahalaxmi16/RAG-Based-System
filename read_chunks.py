import requests
import os
import json
import hashlib
import math
import re
import sys
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

OLLAMA_EMBEDDING_URL = "http://localhost:11434/api/embed"
OLLAMA_EMBEDDING_MODEL = "bge-m3"
HASH_EMBEDDING_DIMENSIONS = 384
USE_OLLAMA = None


def create_hash_embedding(text, dimensions=HASH_EMBEDDING_DIMENSIONS):
    tokens = re.findall(r"[a-zA-Z0-9]+", str(text).lower())
    vector = [0.0] * dimensions
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def create_embedding(text_list):
    global USE_OLLAMA

    if USE_OLLAMA is False:
        return [create_hash_embedding(text) for text in text_list]

    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    try:
        r = requests.post(
            OLLAMA_EMBEDDING_URL,
            json={
                "model": OLLAMA_EMBEDDING_MODEL,
                "input": text_list,
            },
            timeout=20,
        )
        data = r.json()
    except Exception as exc:
        print(f"Ollama embedding failed. Using hash fallback. Reason: {exc}")
        USE_OLLAMA = False
        return [create_hash_embedding(text) for text in text_list]

    if r.status_code == 200 and "embeddings" in data:
        USE_OLLAMA = True
        return data["embeddings"]

    print(f"Ollama embedding unavailable. Using hash fallback. Response: {data}")
    USE_OLLAMA = False
    return [create_hash_embedding(text) for text in text_list]


jsons = os.listdir("jsons")  # List all the jsons 
my_dicts = []
chunk_id = 0

for json_file in jsons:
    if not json_file.lower().endswith(".json"):
        continue

    with open(f"jsons/{json_file}", encoding="utf-8") as f:
        content = json.load(f)
    if not content.get("chunks"):
        continue

    print(f"Creating Embeddings for {json_file}")
    embeddings = create_embedding([c['text'] for c in content['chunks']])
       
    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk) 
# print(my_dicts)

df = pd.DataFrame.from_records(my_dicts)

if not df.empty:
    embedding_lengths = df["embedding"].apply(len)
    dimension_counts = embedding_lengths.value_counts().to_dict()
    if len(dimension_counts) > 1:
        print(
            "Mixed embedding dimensions detected "
            f"{dimension_counts}. Rebuilding all embeddings with hash fallback."
        )
        df["embedding"] = df["text"].apply(create_hash_embedding)

# Save this dataframe
joblib.dump(df, 'embeddings.joblib')
print(f"Saved {len(df)} chunks to embeddings.joblib")
