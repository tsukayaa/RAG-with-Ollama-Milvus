#!/usr/bin/env python3
# utils/test_query.py
"""
Sanity test: encode a few queries with intfloat/e5-base-v2, normalize, and search MILVUS.
Usage:
  python utils/test_query.py --q "apa itu galvanostat?" --topk 5
"""

import argparse
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from pymilvus import Collection, connections
import os

# CONFIG
MILVUS_HOST = os.getenv("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "rag_documents")
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/e5-base-v2")
TOP_K_DEFAULT = 5

def normalize(vec: np.ndarray):
    v = np.array(vec, dtype=np.float32)
    n = np.linalg.norm(v)
    return (v / n).tolist() if n > 0 else v.tolist()

def connect():
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)

def search_query(query: str, topk: int=TOP_K_DEFAULT):
    model = SentenceTransformer(EMBED_MODEL)
    q_emb = model.encode(query, convert_to_numpy=True)
    q_emb = normalize(q_emb)

    col = Collection(COLLECTION_NAME)
    # ensure collection loaded
    col.load()
    search_params = {"metric_type": "COSINE", "params": {"ef": 64}}
    results = col.search(
        data=[q_emb],
        anns_field="embedding",
        param=search_params["params"],
        limit=topk,
        output_fields=["id", "source", "text_snippet"]
    )
    hits = []
    for hit in results[0]:
        # hit.entity may not be present depending on pymilvus version; handle both
        try:
            ent = hit.entity
            ids = ent.get("id")
            src = ent.get("source")
            txt = ent.get("text_snippet")
        except Exception:
            ids = getattr(hit, "id", None)
            src = None
            txt = None
        hits.append({
            "id": ids,
            "score": float(hit.score),
            "source": src,
            "text_snippet": txt
        })
    return hits

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--q", required=False, default=None)
    parser.add_argument("--topk", type=int, default=TOP_K_DEFAULT)
    args = parser.parse_args()

    if args.q is None:
        # sample queries list
        queries = [
            "When did GPT-3 Launched?",
        ]
    else:
        queries = [args.q]

    connect()
    for q in queries:
        print("\n--- QUERY:", q)
        hits = search_query(q, topk=args.topk)
        for i, h in enumerate(hits, 1):
            print(f"{i}. id={h['id']} score={h['score']:.4f} source={h['source']}")
            snippet = h.get("text_snippet") or ""
            print("   snippet:", (snippet[:300] + "...") if len(snippet)>300 else snippet)
