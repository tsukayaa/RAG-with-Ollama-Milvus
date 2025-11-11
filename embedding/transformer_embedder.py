#!/usr/bin/env python3
"""
src/embedding/transformer_embedder.py

Production-ready embedder.

Responsibilities:
- Read chunk JSONL files from data/processed/chunks/
- Compute embeddings in batches using sentence-transformers (default) or other HF model
- Save embeddings (.npy) and metadata (.jsonl) per chunk-file
- Produce a "to-upsert" JSONL (id, embedding, metadata) that can be used by the vector-store upsert script

Usage:
    python src/embedding/transformer_embedder.py
    python src/embedding/transformer_embedder.py --file data/processed/chunks/Doc1_safe.jsonl
    python src/embedding/transformer_embedder.py --model intfloat/e5-base-v2 --batch_size 16 --device cpu --no_normalize
"""

from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
from datetime import datetime
import os
import sys

# --------------------
# CONFIGURABLE CONSTANTS (industry standard: tunables on top)
# --------------------
CHUNKS_DIR = Path("data/processed/chunks")
EMBEDDINGS_DIR = Path("data/processed/embeddings")
UPsert_DIR = Path("data/processed/upsert_payloads")  # payloads ready for vector DB upsert

# Switch default to intfloat/e5-base-v2 (higher quality than MiniLM; heavier on CPU)
DEFAULT_MODEL = os.getenv("EMBED_MODEL", "intfloat/e5-base-v2")

# For CPU-only machines, smaller batch size is safer for heavy models like e5-base-v2.
# Users with a GPU can increase this (use EMBED_BATCH_SIZE env var to override).
DEFAULT_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))

DEFAULT_DEVICE = os.getenv("EMBED_DEVICE", "cpu")  # "cpu" or "cuda"
DEFAULT_NORMALIZE = os.getenv("EMBED_NORMALIZE", "1") in ("1", "true", "True")

LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s %(levelname)s: %(message)s"

# --------------------
# Logging
# --------------------
logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger("embedder")

# --------------------
# Optional imports & model loader
# --------------------
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTE = True
except Exception:
    HAS_SENTE = False

if not HAS_SENTE:
    raise RuntimeError("sentence-transformers not installed. Install via `pip install sentence-transformers`")

# --------------------
# Helpers
# --------------------
def ensure_dirs():
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    UPsert_DIR.mkdir(parents=True, exist_ok=True)

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            items.append(json.loads(line))
    return items

def save_numpy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Save as float32 for smaller footprint and compatibility
    np.save(str(path), arr.astype(np.float32))
    logger.info("Saved embeddings numpy to %s (shape=%s dtype=%s)", path, arr.shape, arr.dtype)

def save_jsonl(path: Path, items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    logger.info("Saved jsonl to %s (items=%d)", path, len(items))

def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    L2-normalize 2D array row-wise. Useful for cosine-similarity based retrieval.
    """
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return x / norms

def build_upsert_payload(chunk_items: List[Dict[str, Any]], embeddings: np.ndarray) -> List[Dict[str, Any]]:
    """
    Build list of dict payloads:
    { "id": chunk_id, "embedding": [float...], "metadata": {source, chunk_index, created_at, text_snippet} }
    We keep a short text_snippet for traceability (e.g., first 300 chars).
    """
    payloads: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunk_items):
        # convert to python floats (ensure JSON serializable)
        emb = embeddings[idx].astype(float).tolist()
        payloads.append({
            "id": chunk["id"],
            "embedding": emb,
            "metadata": {
                "source": chunk.get("source"),
                "chunk_index": chunk.get("chunk_index"),
                "created_at": chunk.get("created_at"),
                "text_snippet": chunk.get("text", "")[:300]
            }
        })
    return payloads

# --------------------
# Core embedding flow
# --------------------
class Embedder:
    def __init__(self,
                 model_name: str = DEFAULT_MODEL,
                 device: str = DEFAULT_DEVICE,
                 batch_size: int = DEFAULT_BATCH_SIZE,
                 normalize: bool = DEFAULT_NORMALIZE):
        logger.info("Initializing embedder model=%s device=%s batch_size=%d normalize=%s", model_name, device, batch_size, normalize)
        self.model_name = model_name
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.normalize = bool(normalize)

        # Load model. SentenceTransformer supports many HF models; for large models user should ensure model is cached locally.
        try:
            # SentenceTransformer automatically uses device argument; for torch usage "cuda" or "cpu".
            self.model = SentenceTransformer(model_name, device=device)
        except Exception as e:
            logger.exception("Failed to load SentenceTransformer model %s: %s", model_name, e)
            raise

        # dimension for downstream checks
        try:
            self.dim = self.model.get_sentence_embedding_dimension()
        except Exception:
            # fallback: embed a dummy string to get dim
            logger.debug("Embedding a dummy string to infer embedding dimension.")
            self.dim = self.model.encode([""], convert_to_numpy=True).shape[1]
        logger.info("Embedder ready (dim=%d)", self.dim)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Batch-embed list of texts.
        Returns numpy array shape (n, d), dtype float32
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        all_embeddings: List[np.ndarray] = []
        total = len(texts)
        for i in range(0, total, self.batch_size):
            batch = texts[i:i + self.batch_size]
            try:
                emb = self.model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
                if emb is None:
                    raise RuntimeError("Model returned None embedding")
                # ensure dtype float32 for storage and speed
                emb = np.asarray(emb, dtype=np.float32)
                all_embeddings.append(emb)
                logger.debug("Embedded batch %d..%d -> shape %s", i, i+len(batch), emb.shape)
            except Exception as e:
                # best-effort: if a batch fails, log and try to embed items individually
                logger.exception("Batch embedding failed for items %d..%d: %s. Falling back to single-item encoding.", i, i+len(batch), e)
                for j, txt in enumerate(batch):
                    try:
                        single = self.model.encode([txt], show_progress_bar=False, convert_to_numpy=True)
                        single = np.asarray(single, dtype=np.float32)
                        all_embeddings.append(single)
                    except Exception as e2:
                        logger.exception("Failed to embed single item index %d (global index %d): %s", j, i + j, e2)
                        # append zero vector to keep alignment
                        all_embeddings.append(np.zeros((1, self.dim), dtype=np.float32))

        if all_embeddings:
            stacked = np.vstack(all_embeddings).astype(np.float32)
            if self.normalize:
                stacked = l2_normalize_rows(stacked)
            return stacked
        return np.zeros((0, self.dim), dtype=np.float32)

    def process_chunk_file(self, jsonl_path: Path, force: bool = False) -> Tuple[Path, Path, Path]:
        """
        Process a single chunks JSONL file:
        - read chunk items
        - compute embeddings
        - save embeddings numpy: data/processed/embeddings/<base>_embeddings.npy
        - save metadata jsonl (list of chunk metadata only): data/processed/embeddings/<base>_metadata.jsonl
        - save upsert payload jsonl: data/processed/upsert_payloads/<base>_upsert.jsonl
        Returns tuple(paths): (npy_path, metadata_jsonl_path, upsert_jsonl_path)
        """
        ensure_dirs()
        base = jsonl_path.stem
        npy_path = EMBEDDINGS_DIR / f"{base}_embeddings.npy"
        meta_path = EMBEDDINGS_DIR / f"{base}_metadata.jsonl"
        upsert_path = UPsert_DIR / f"{base}_upsert.jsonl"

        if npy_path.exists() and meta_path.exists() and upsert_path.exists() and not force:
            logger.info("Embeddings/metadata/upsert already exist for %s -> skipping (use --force)", base)
            return npy_path, meta_path, upsert_path

        items = read_jsonl(jsonl_path)
        if not items:
            logger.warning("No chunk items found in %s", jsonl_path)
            return npy_path, meta_path, upsert_path

        texts = [it.get("text", "") for it in items]
        logger.info("Embedding %d chunks from %s", len(texts), jsonl_path.name)
        embeddings = self.embed_texts(texts)  # numpy array

        # save embeddings (npy)
        save_numpy(npy_path, embeddings)

        # save metadata (id, source, chunk_index, created_at)
        meta_items = []
        for it in items:
            meta_items.append({
                "id": it.get("id"),
                "source": it.get("source"),
                "chunk_index": it.get("chunk_index"),
                "created_at": it.get("created_at")
            })
        save_jsonl(meta_path, meta_items)

        # build upsert payload and save
        upsert_payload = build_upsert_payload(items, embeddings)
        save_jsonl(upsert_path, upsert_payload)

        logger.info("Finished embedding for %s: emb_shape=%s", jsonl_path.name, embeddings.shape)
        return npy_path, meta_path, upsert_path

    def process_all(self, force: bool = False) -> Dict[str, Any]:
        ensure_dirs()
        jsonl_files = sorted(CHUNKS_DIR.glob("*.jsonl"))
        summary = {"generated_at": datetime.utcnow().isoformat() + "Z", "files": {}, "total_files": 0}
        for f in jsonl_files:
            try:
                npy_path, meta_path, upsert_path = self.process_chunk_file(f, force=force)
                summary["files"][f.name] = {
                    "npy": str(npy_path),
                    "metadata": str(meta_path),
                    "upsert_payload": str(upsert_path)
                }
                summary["total_files"] += 1
            except Exception as e:
                logger.exception("Failed embedding file %s: %s", f, e)
        # write summary
        summary_path = EMBEDDINGS_DIR / "embedding_summary.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        logger.info("Embedding summary saved to %s", summary_path)
        return summary

# --------------------
# CLI
# --------------------
def _parse_args():
    p = argparse.ArgumentParser(description="Embed chunk JSONL files into vectors (sentence-transformers).")
    p.add_argument("--file", "-f", type=str, help="Single chunks jsonl file to embed (path)")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Embedding model name (sentence-transformers/HF)")
    p.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Device to run model on ('cpu' or 'cuda')")
    p.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size for embeddings")
    p.add_argument("--force", action="store_true", help="Force re-embedding even if outputs exist")
    p.add_argument("--no_normalize", action="store_true", help="Disable L2 normalization of embeddings (cosine retrieval usually expects normalized vectors)")
    return p.parse_args()

def main() -> int:
    args = _parse_args()
    normalize = not args.no_normalize
    try:
        embedder = Embedder(model_name=args.model, device=args.device, batch_size=args.batch_size, normalize=normalize)
    except Exception as e:
        logger.error("Failed to initialize embedder: %s", e)
        return 2

    try:
        if args.file:
            p = Path(args.file)
            if not p.exists():
                logger.error("File not found: %s", p)
                return 2
            embedder.process_chunk_file(p, force=args.force)
        else:
            embedder.process_all(force=args.force)
    except Exception as e:
        logger.exception("Embedding failed: %s", e)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
