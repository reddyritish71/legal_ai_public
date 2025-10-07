# scripts/ingest.py
"""
Script to ingest legal case PDF documents, split them into text chunks,
compute embeddings, and save the results for later retrieval or search.

This script supports both OpenAI embeddings (if API key is set) and
local embeddings via SentenceTransformers.
"""

import os
import argparse
import json
import uuid
from dotenv import load_dotenv

load_dotenv()

import pdfplumber
from tqdm import tqdm
import numpy as np

# ----------------------------
# Configuration
# ----------------------------
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
USE_OPENAI = bool(OPENAI_KEY)


# ----------------------------
# Utility Functions
# ----------------------------
def chunk_text(text: str, max_words: int = 250) -> list[str]:
    """
    Split a block of text into smaller chunks with a maximum number of words.

    Args:
        text (str): The input text to split.
        max_words (int): Maximum number of words per chunk.

    Returns:
        List[str]: List of text chunks.
    """
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + max_words])
        chunks.append(chunk)
        i += max_words
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Generate vector embeddings for a list of texts.

    Uses OpenAI embeddings if API key is available, otherwise falls back
    to SentenceTransformers local model.
    """
    if USE_OPENAI:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_KEY)
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        return [item.embedding for item in response.data]
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()


# ----------------------------
# Main Ingestion Function
# ----------------------------
def ingest_case(case_id: str, docs_dir: str, out_dir: str = "vectorstore") -> None:
    """
    Ingest all PDF documents for a case, split text into chunks, generate embeddings,
    and save the embeddings, text chunks, and metadata to disk.

    Args:
        case_id (str): Unique identifier for the legal case.
        docs_dir (str): Directory containing PDF documents for the case.
        out_dir (str): Directory to save embeddings, texts, and metadata.
    """
    os.makedirs(out_dir, exist_ok=True)
    texts = []
    metas = []

    # Iterate over all PDF files in the documents directory
    for fname in sorted(os.listdir(docs_dir)):
        if not fname.lower().endswith(".pdf"):
            continue
        path = os.path.join(docs_dir, fname)
        print("Processing", path)

        with pdfplumber.open(path) as pdf:
            for pno, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                chunks = chunk_text(raw_text, max_words=300)

                for idx, chunk in enumerate(chunks):
                    if not chunk.strip():
                        continue
                    chunk_id = str(uuid.uuid4())
                    meta = {
                        "case_id": case_id,
                        "doc_filename": fname,
                        "page_no": pno,
                        "chunk_idx": idx,
                        "chunk_id": chunk_id
                    }
                    texts.append(chunk)
                    metas.append(meta)

    if not texts:
        print("No text extracted for case", case_id)
        return

    # Compute embeddings in batches for efficiency
    batch_size = 64
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch_texts = texts[i:i + batch_size]
        batch_embeddings = embed_texts(batch_texts)
        embeddings.extend(batch_embeddings)

    embeddings_array = np.array(embeddings, dtype=np.float32)

    # Save embeddings, text chunks, and metadata to disk
    out_prefix = os.path.join(out_dir, case_id)
    np.save(out_prefix + "_embeds.npy", embeddings_array)

    with open(out_prefix + "_texts.json", "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False, indent=2)

    with open(out_prefix + "_metas.json", "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False, indent=2)

    print(f"Saved embeddings, texts, and metadata for case {case_id} to {out_dir}")

# ----------------
