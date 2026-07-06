import os
import json
import math
import re
import sys
from collections import Counter
from typing import List, Tuple

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "for",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "which",
}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks


def load_texts_from_jsons(json_dir: str) -> List[Tuple[str, str]]:
    """Return list of (source, text) tuples from JSON files in `json_dir`.
    Expects each JSON to have a top-level `text` field.
    """
    items = []
    if not os.path.exists(json_dir):
        return items
    for fname in os.listdir(json_dir):
        if not fname.lower().endswith(".json"):
            continue
        path = os.path.join(json_dir, fname)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                text = data.get("text") or data.get("transcript") or ""
                if text:
                    items.append((fname, text))
        except Exception:
            continue
    return items


def get_embedding_openai(texts: List[str]):
    try:
        import openai
    except Exception:
        raise RuntimeError("openai package not installed")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set")
    openai.api_key = key
    resp = openai.Embedding.create(model="text-embedding-3-small", input=texts)
    return [r["embedding"] for r in resp["data"]]


def get_embedding_local(texts: List[str]):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        raise RuntimeError("sentence-transformers not available")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embs = model.encode(texts, show_progress_bar=False)
    return [list(e) for e in embs]


def tokenize(text: str) -> List[str]:
    return [
        term
        for term in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if term not in STOPWORDS
    ]


def build_lexical_index(chunks: List[Tuple[str, str]]):
    doc_freq = Counter()
    term_counts = []
    for _, text in chunks:
        counts = Counter(tokenize(text))
        term_counts.append(counts)
        doc_freq.update(counts.keys())

    doc_count = max(len(chunks), 1)
    idf = {
        term: math.log((doc_count + 1) / (freq + 1)) + 1
        for term, freq in doc_freq.items()
    }
    return {
        "backend": "lexical",
        "chunks": chunks,
        "term_counts": term_counts,
        "idf": idf,
    }


def lexical_score(query_counts: Counter, doc_counts: Counter, idf: dict) -> float:
    if not query_counts or not doc_counts:
        return 0.0

    dot = 0.0
    query_norm = 0.0
    doc_norm = 0.0

    for term, count in query_counts.items():
        weight = count * idf.get(term, 1.0)
        query_norm += weight * weight
        dot += weight * doc_counts.get(term, 0) * idf.get(term, 1.0)

    for term, count in doc_counts.items():
        weight = count * idf.get(term, 1.0)
        doc_norm += weight * weight

    if query_norm == 0.0 or doc_norm == 0.0:
        return 0.0
    return dot / math.sqrt(query_norm * doc_norm)


def build_index(chunks: List[Tuple[str, str]]):
    """chunks: list of (source, chunk_text)"""
    texts = [c[1] for c in chunks]
    # Choose embedding provider
    try:
        embs = get_embedding_openai(texts)
    except Exception:
        try:
            embs = get_embedding_local(texts)
        except Exception:
            return build_lexical_index(chunks)

    # Normalize vectors
    import numpy as np

    mat = np.array(embs, dtype=float)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms

    index = {
        "backend": "embeddings",
        "chunks": chunks,
        "embeddings": mat,
    }
    return index


def query_index(index, question: str, top_k: int = 3):
    if index.get("backend") == "lexical":
        query_counts = Counter(tokenize(question))
        scores = [
            lexical_score(query_counts, doc_counts, index["idf"])
            for doc_counts in index["term_counts"]
        ]
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {
                "source": index["chunks"][i][0],
                "score": float(scores[i]),
                "text": index["chunks"][i][1],
            }
            for i in idxs
        ]

    # embed question
    try:
        q_emb = get_embedding_openai([question])[0]
    except Exception:
        q_emb = get_embedding_local([question])[0]

    import numpy as np

    q = np.array(q_emb, dtype=float)
    q = q / (np.linalg.norm(q) + 1e-12)
    mat = index["embeddings"]
    sims = mat.dot(q)
    idxs = list(np.argsort(-sims)[:top_k])
    results = []
    for i in idxs:
        src, txt = index["chunks"][i]
        results.append({"source": src, "score": float(sims[i]), "text": txt})
    return results


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def make_extractive_answer(question: str, results: List[dict], max_sentences: int = 4) -> str:
    query_terms = set(tokenize(question))
    if not query_terms:
        return ""

    scored = []
    for result in results:
        for sentence in split_sentences(result["text"]):
            sentence_terms = set(tokenize(sentence))
            if not sentence_terms:
                continue
            overlap = len(query_terms & sentence_terms)
            score = overlap + float(result.get("score", 0.0))
            if overlap:
                scored.append((score, sentence))

    if not scored and results:
        return results[0]["text"][:500].strip()

    picked = []
    seen = set()
    for _, sentence in sorted(scored, key=lambda item: item[0], reverse=True):
        key = sentence.lower()
        if key in seen:
            continue
        picked.append(sentence)
        seen.add(key)
        if len(picked) >= max_sentences:
            break

    return " ".join(picked)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Minimal RAG: build index from jsons/ and query")
    p.add_argument("--jsons", default="jsons", help="Directory with transcription JSONs")
    p.add_argument("--build", action="store_true", help="Build index and save to disk")
    p.add_argument("--query", default=None, help="Question to query against the index")
    p.add_argument("--no-answer", action="store_true", help="Only print retrieved chunks")
    p.add_argument("--chunksize", type=int, default=200, help="Chunk size in words")
    p.add_argument("--overlap", type=int, default=50, help="Chunk overlap in words")
    args = p.parse_args()

    items = load_texts_from_jsons(args.jsons)
    if not items:
        print("No JSON transcripts found in", args.jsons)
        print("Place transcript JSONs exported by `stt.py` into that folder, each with a top-level 'text' field.")
        raise SystemExit(2)

    chunks = []
    for src, text in items:
        for c in chunk_text(text, chunk_size=args.chunksize, overlap=args.overlap):
            chunks.append((src, c))

    print(f"Built {len(chunks)} chunks from {len(items)} source documents.")
    index = build_index(chunks)
    if args.build:
        import pickle

        with open("rag_index.pkl", "wb") as fh:
            pickle.dump(index, fh)
        print("Index saved to rag_index.pkl")

    if args.query:
        res = query_index(index, args.query, top_k=5)
        if not args.no_answer:
            answer = make_extractive_answer(args.query, res)
            if answer:
                print(f"\nAnswer:\n{answer}\n")
        for r in res:
            print(f"---\nSource: {r['source']} (score={r['score']:.3f})\n{r['text'][:400]}\n")
