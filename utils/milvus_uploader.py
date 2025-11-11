#!/usr/bin/env python3
# utils/milvus_uploader.py
"""
Milvus uploader for JSONL with string IDs.
- Adds INT64 auto-increment 'id' primary key for Milvus/LangChain.
- Stores original JSON ID in 'chunkcomefrom'.
- Validates embedding dimension.
- Optional --force to drop & recreate collection if schema differs.
"""

import os
import json
import glob
import argparse
import logging
from tqdm import tqdm
from dotenv import load_dotenv
from pymilvus import connections, utility, Collection, FieldSchema, CollectionSchema, DataType
import numpy as np

# -----------------------
# Config / Defaults
# -----------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR_DEFAULT = os.path.join(PROJECT_ROOT, "data", "processed", "upsert_payloads")
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

MILVUS_HOST = os.getenv("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")

COLLECTION_NAME = "rag_documents"
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
BATCH_SIZE_DEFAULT = int(os.getenv("BATCH_SIZE", "128"))

# -----------------------
# Logging
# -----------------------
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("milvus_uploader")

# -----------------------
# Milvus helpers
# -----------------------
def normalize_vector(vec):
    a = np.array(vec, dtype=np.float32)
    norm = np.linalg.norm(a)
    if norm == 0:
        return a.tolist()
    return (a / norm).tolist()

def connect_milvus():
    logger.info(f"Connecting to Milvus at {MILVUS_HOST}:{MILVUS_PORT} ...")
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
    logger.info("✅ Connected to Milvus.")

def create_collection_schema():
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBED_DIM),
        FieldSchema(name="chunkcomefrom", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="text_snippet", dtype=DataType.VARCHAR, max_length=4096),
    ]
    schema = CollectionSchema(
        fields,
        description="RAG document embeddings (id, embedding, chunkcomefrom, source, text_snippet)",
        enable_dynamic_field=False
    )
    return schema

def collection_exists_and_matches(name):
    if not utility.has_collection(name):
        return False
    col = Collection(name)
    schema_fields = {f.name: f.dtype for f in col.schema.fields}
    desired = {
        "id": DataType.INT64,
        "embedding": DataType.FLOAT_VECTOR,
        "chunkcomefrom": DataType.VARCHAR,
        "source": DataType.VARCHAR,
        "text_snippet": DataType.VARCHAR,
    }
    for k, v in desired.items():
        if k not in schema_fields or schema_fields[k] != v:
            return False
    return True

def safe_create_collection(name, force=False):
    if utility.has_collection(name):
        if force:
            logger.warning(f"Dropping existing collection '{name}' due to --force ...")
            utility.drop_collection(name)
        elif collection_exists_and_matches(name):
            logger.info(f"Collection '{name}' already exists and matches expected schema.")
            return Collection(name)
        else:
            logger.error(f"Collection '{name}' exists but schema does not match. Use --force to recreate.")
            raise SystemExit(1)
    schema = create_collection_schema()
    col = Collection(name, schema)
    logger.info(f"✅ Collection '{name}' created.")
    return col

def create_index_after_insert(collection, index_params=None):
    if index_params is None:
        index_params = {
            "index_type": os.getenv("MILVUS_INDEX_TYPE", "HNSW"),
            "metric_type": os.getenv("MILVUS_METRIC_TYPE", "COSINE"),
            "params": {
                "M": int(os.getenv("MILVUS_INDEX_M", "16")),
                "efConstruction": int(os.getenv("MILVUS_EF_CONSTRUCTION", "200"))
            }
        }
    logger.info(f"Creating index on collection {collection.name} with params: {index_params}")
    collection.create_index(field_name="embedding", index_params=index_params)
    collection.load()
    logger.info("Collection loaded into memory for search.")

# -----------------------
# JSONL parsing
# -----------------------
def load_upsert_payloads(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                logger.warning(f"Skipping invalid JSON on line {i} in {file_path}")
                continue

def validate_and_extract(doc):
    doc_id = doc.get("id")  # original string ID
    embedding = doc.get("embedding")
    meta = doc.get("metadata", {})
    source = meta.get("source", meta.get("file", "unknown"))
    text_snip = meta.get("text_snippet", meta.get("text", ""))

    if not embedding or not isinstance(embedding, (list, tuple)):
        logger.debug(f"Skipping doc {doc_id}: missing or invalid embedding.")
        return None
    if len(embedding) != EMBED_DIM:
        logger.warning(f"Skipping doc {doc_id}: embedding dim {len(embedding)} != expected {EMBED_DIM}")
        return None

    embedding = normalize_vector(embedding)
    return (embedding, str(doc_id), str(source), str(text_snip))

def batch_upsert(collection, payloads_iter, batch_size=BATCH_SIZE_DEFAULT):
    emb_batch, chunkfrom_batch, src_batch, txt_batch = [], [], [], []
    inserted = 0

    for doc in tqdm(payloads_iter, desc="Processing", unit="doc"):
        parsed = validate_and_extract(doc)
        if parsed is None:
            continue
        embedding, chunkfrom, source, text_snip = parsed

        emb_batch.append(embedding)
        chunkfrom_batch.append(chunkfrom)
        src_batch.append(source)
        txt_batch.append(text_snip)

        if len(emb_batch) >= batch_size:
            collection.insert([emb_batch, chunkfrom_batch, src_batch, txt_batch])
            inserted += len(emb_batch)
            emb_batch, chunkfrom_batch, src_batch, txt_batch = [], [], [], []

    if emb_batch:
        collection.insert([emb_batch, chunkfrom_batch, src_batch, txt_batch])
        inserted += len(emb_batch)

    logger.info(f"✅ Inserted ~{inserted} entities (attempted).")

# -----------------------
# Main
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="Milvus uploader for JSONL with string IDs")
    parser.add_argument("--data_dir", type=str, default=DATA_DIR_DEFAULT)
    parser.add_argument("--collection", type=str, default=COLLECTION_NAME)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE_DEFAULT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logger.info(f"PROJECT_ROOT: {PROJECT_ROOT}")
    logger.info(f"DATA_DIR: {args.data_dir}")
    connect_milvus()

    collection = safe_create_collection(args.collection, force=args.force)

    jsonl_files = sorted(glob.glob(os.path.join(args.data_dir, "*.jsonl")))
    if not jsonl_files:
        logger.warning(f"No upsert files found in {args.data_dir}")
        return

    for fp in jsonl_files:
        logger.info(f"Processing file: {fp}")
        payloads = load_upsert_payloads(fp)
        batch_upsert(collection, payloads, batch_size=args.batch_size)

    logger.info("Flushing collection...")
    collection.flush()
    create_index_after_insert(collection)
    logger.info(f"Final total entities reported by Milvus: {collection.num_entities}")

if __name__ == "__main__":
    main()
