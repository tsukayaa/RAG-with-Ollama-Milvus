#!/usr/bin/env python3
"""
src/ingestion/splitter.py

Production-ready document chunker.

- Reads .txt files from data/processed/
- Splits text into chunks (character-based by default)
- Optional token-aware splitting if tiktoken is installed
- Writes one JSONL file per source into data/processed/chunks/
- Writes summary JSON metadata to data/processed/chunks_metadata.json

Usage:
    python src/ingestion/splitter.py
    python src/ingestion/splitter.py --file data/processed/Doc1_safe.txt
    python src/ingestion/splitter.py --chunk_size 1000 --chunk_overlap 200 --force
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

# --------------------
# CONFIGURABLE CONSTANTS (industry standard: keep tunables here)
# --------------------
PROCESSED_DIR = Path("data/processed")
CHUNKS_DIR = PROCESSED_DIR / "chunks"
METADATA_PATH = PROCESSED_DIR / "chunks_metadata.json"

# Default chunking (character-based fallback)
DEFAULT_CHUNK_SIZE = 1000       # characters
DEFAULT_CHUNK_OVERLAP = 200     # characters

# Token-aware defaults (if using tiktoken)
TOKEN_AWARE = False             # set True to prefer token-based splitting (if tiktoken installed)
DEFAULT_TOKEN_CHUNK = 750       # tokens
DEFAULT_TOKEN_OVERLAP = 150     # tokens

# Logging
LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s %(levelname)s: %(message)s"

# --------------------
# Setup logging
# --------------------
logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger("splitter")

# --------------------
# Optional token-splitting support (tiktoken)
# --------------------
HAS_TIKTOKEN = False
try:
    import tiktoken  # type: ignore
    HAS_TIKTOKEN = True
    logger.debug("tiktoken available: token-aware splitting supported")
except Exception:
    logger.debug("tiktoken not installed; falling back to character-based splitting")

# Use LangChain splitter
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter
except Exception as e:
    raise RuntimeError("langchain must be installed to use splitter. Install via pip install langchain") from e

# --------------------
# Helpers
# --------------------
def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

def load_processed_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def _write_jsonl(out_path: Path, items: List[Dict[str, Any]]) -> None:
    with out_path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    logger.info("Wrote %d chunks to %s", len(items), out_path)

# --------------------
# Core splitting logic
# --------------------
def split_text_character_based(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_text(text)

def split_text_token_based(text: str, token_chunk: int, token_overlap: int, encoding_name: str = "gpt2") -> List[str]:
    """
    Token-aware splitting using LangChain's TokenTextSplitter (which relies on tiktoken),
    or a local tiktoken encode. If tiktoken isn't available, this function should not be used.
    """
    if not HAS_TIKTOKEN:
        raise RuntimeError("Token-based splitting requested but tiktoken not available")
    splitter = TokenTextSplitter(chunk_size=token_chunk, chunk_overlap=token_overlap, encoding_name=encoding_name)
    return splitter.split_text(text)

def create_chunks_for_file(txt_path: Path,
                           use_token: bool,
                           chunk_size: int,
                           chunk_overlap: int,
                           token_chunk: int,
                           token_overlap: int,
                           force: bool = False) -> List[Dict[str, Any]]:
    ensure_dirs()
    base = txt_path.stem
    out_file = CHUNKS_DIR / f"{base}.jsonl"
    if out_file.exists() and not force:
        logger.info("Chunks already exist for %s -> %s (use --force to overwrite)", txt_path.name, out_file)
        # load and return existing
        items = []
        with out_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                items.append(json.loads(line))
        return items

    raw = load_processed_txt(txt_path)
    # We preserve header in chunking; if you want to remove metadata header, implement cleaning here.
    text_to_split = raw

    logger.info("Splitting %s (use_token=%s)", txt_path.name, use_token)
    if use_token and HAS_TIKTOKEN:
        pieces = split_text_token_based(text_to_split, token_chunk, token_overlap)
    else:
        pieces = split_text_character_based(text_to_split, chunk_size, chunk_overlap)

    logger.info("Generated %d pieces for %s", len(pieces), txt_path.name)
    items: List[Dict[str, Any]] = []
    now = datetime.utcnow().isoformat() + "Z"
    for i, p in enumerate(pieces):
        items.append({
            "id": f"{base}_chunk_{i}",
            "source": txt_path.name,
            "chunk_index": i,
            "text": p,
            "created_at": now
        })

    _write_jsonl(out_file, items)
    return items

# --------------------
# Batch processing & metadata
# --------------------
def process_all_files(use_token: bool, chunk_size: int, chunk_overlap: int,
                      token_chunk: int, token_overlap: int, force: bool = False) -> Dict[str, Any]:
    ensure_dirs()
    txt_files = sorted(PROCESSED_DIR.glob("*.txt"))
    if not txt_files:
        logger.warning("No processed .txt files found in %s. Run loader first.", PROCESSED_DIR)
        return {}

    summary: Dict[str, Any] = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "files": {},
        "total_files": 0,
        "total_chunks": 0
    }

    for txt in txt_files:
        logger.info("Processing file: %s", txt.name)
        chunks = create_chunks_for_file(txt, use_token, chunk_size, chunk_overlap, token_chunk, token_overlap, force=force)
        summary["files"][txt.name] = {
            "chunk_file": str(CHUNKS_DIR / f"{txt.stem}.jsonl"),
            "num_chunks": len(chunks)
        }
        summary["total_files"] += 1
        summary["total_chunks"] += len(chunks)

    # write metadata summary
    with METADATA_PATH.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    logger.info("Wrote metadata summary to %s", METADATA_PATH)
    return summary

# --------------------
# CLI
# --------------------
def _parse_args():
    p = argparse.ArgumentParser(description="Chunk processed .txt files into JSONL chunks.")
    p.add_argument("--file", "-f", type=str, help="Single processed txt file to chunk (path)")
    p.add_argument("--chunk_size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size in characters")
    p.add_argument("--chunk_overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="Chunk overlap in characters")
    p.add_argument("--token_aware", action="store_true", help="Use token-aware splitting (requires tiktoken)")
    p.add_argument("--token_chunk", type=int, default=DEFAULT_TOKEN_CHUNK, help="Chunk size in tokens (token-aware)")
    p.add_argument("--token_overlap", type=int, default=DEFAULT_TOKEN_OVERLAP, help="Token overlap (token-aware)")
    p.add_argument("--force", action="store_true", help="Force re-chunking even if chunks exist")
    return p.parse_args()

def main() -> int:
    args = _parse_args()
    use_token = args.token_aware and HAS_TIKTOKEN
    try:
        if args.file:
            txt = Path(args.file)
            if not txt.exists():
                logger.error("File not found: %s", txt)
                return 2
            create_chunks_for_file(txt, use_token, args.chunk_size, args.chunk_overlap, args.token_chunk, args.token_overlap, force=args.force)
            logger.info("Done chunking single file: %s", txt)
        else:
            process_all_files(use_token, args.chunk_size, args.chunk_overlap, args.token_chunk, args.token_overlap, force=args.force)
            logger.info("Done chunking all files.")
    except Exception as e:
        logger.exception("Error during chunking: %s", e)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
