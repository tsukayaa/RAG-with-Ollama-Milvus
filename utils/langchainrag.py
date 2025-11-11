#!/usr/bin/env python3
"""
RAG Pipeline without LangChain
- Milvus 2.5.5
- SentenceTransformers e5-base-v2
- Ollama Qwen 2.5 3B-Instruct
- All metadata returned
- Query refinement + final answer
"""

import os
from typing import List
from pymilvus import (
    Collection, CollectionSchema, FieldSchema, DataType,
    connections, utility
)
from sentence_transformers import SentenceTransformer
import numpy as np
import ollama

# -------------------------------
# Config / Environment Variables
# -------------------------------
MILVUS_HOST = os.getenv("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "rag_documents")
INDEX_TYPE = os.getenv("MILVUS_INDEX_TYPE", "HNSW")
METRIC_TYPE = os.getenv("MILVUS_METRIC_TYPE", "COSINE")
INDEX_M = int(os.getenv("MILVUS_INDEX_M", "16"))
EF_CONSTRUCTION = int(os.getenv("MILVUS_EF_CONSTRUCTION", "200"))
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
EMBEDDING_DIM = 768  # e5-base-v2 dimensi output

# -------------------------------
# Connect to Milvus
# -------------------------------
connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)

# -------------------------------
# Milvus Collection Setup
# -------------------------------
if not utility.has_collection(COLLECTION_NAME):
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        FieldSchema(name="chunkcomefrom", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="text_snippet", dtype=DataType.VARCHAR, max_length=2048),
    ]
    schema = CollectionSchema(fields, description="RAG document chunks")
    collection = Collection(COLLECTION_NAME, schema=schema)
else:
    collection = Collection(COLLECTION_NAME)

# Create index if not exist
print("collection:", collection)
print("checking has_index for 'embedding'")
print("type:", type("embedding"))

# -------------------------------
# Embedding Model
# -------------------------------
embedding_model = SentenceTransformer("intfloat/e5-base-v2")

def embed_text(texts: List[str]) -> np.ndarray:
    return embedding_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

# -------------------------------
# Ollama Qwen 2.5 LLM
# -------------------------------
ollama_model = "qwen2.5:3b-instruct"

def ollama_chat(prompt: str) -> str:
    response = ollama.chat(model=ollama_model, messages=[{"role": "user", "content": prompt}])
    return response.get("message", {}).get("content", "")

# -------------------------------
# Milvus Retriever
# -------------------------------
def retrieve_docs(query_vector: np.ndarray, top_k: int = TOP_K):
    # ef hanya untuk search, bukan efConstruction
    search_params = {"ef": EF_CONSTRUCTION}  # ef untuk search
    collection.load()
    results = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        output_fields=["chunkcomefrom", "source", "text_snippet"]
    )

    docs = []
    for hits in results:
        for hit in hits:
            docs.append({
                "id": hit.id,
                "chunkcomefrom": hit.entity.get("chunkcomefrom"),
                "source": hit.entity.get("source"),
                "text_snippet": hit.entity.get("text_snippet"),
                "score": hit.distance
            })
    return docs

# -------------------------------
# RAG Pipeline
# -------------------------------
def rag_pipeline(user_query: str, top_k: int = TOP_K) -> str:
    # Step 1: Query refinement
    refine_prompt = f"Refine the user query for better retrieval:\n\nQuery: {user_query}\n\nRefined Query:"
    refined_query = ollama_chat(refine_prompt)
    
    # Step 2: Embed refined query
    query_vector = embed_text([refined_query])[0].astype(np.float32)
    query_vector /= np.linalg.norm(query_vector)  # normalisasi untuk COSINE
    # Step 3: Retrieve top_k docs
    docs = retrieve_docs(query_vector, top_k=top_k)
    context_text = "\n\n".join([d["text_snippet"] for d in docs])
    
    # Step 4: Generate final answer
    answer_prompt = f"""
    You are an assistant that answers questions strictly based on the retrieved documents.
    Do not use any internal knowledge. If the documents do not contain the answer, reply: 'Information not available in the documents.'

    Documents:
    {context_text}

    Question:
    {user_query}

    Answer concisely:
    """
    final_answer = ollama_chat(answer_prompt)
    
    return final_answer

# -------------------------------
# Example usage
# -------------------------------
if __name__ == "__main__":
   
    print("=== RAG Pipeline Ready ===")
    while True:
        query = input("\nEnter your question (or 'exit' to quit): ")
        if query.lower() == "exit":
            break
        answer = rag_pipeline(query)
        print("\n[Answer]:\n", answer)
