"""
ingest.py — Document Ingestion Pipeline
Loads a text/PDF knowledge base → chunks → embeds → stores in ChromaDB
"""

import os
import re
import logging
import chromadb
from chromadb.utils import embedding_functions

import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ─── Chunking ─────────────────────────────────────────────────────────────────

def load_text_document(path: str) -> str:
    """Load a plain-text knowledge base file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf_document(path: str) -> str:
    """Load and extract text from a PDF file."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        logger.info(f"Loaded PDF: {path} — {len(reader.pages)} pages")
        return text
    except ImportError:
        raise ImportError("pypdf not installed. Run: pip install pypdf")


def load_document(path: str) -> str:
    """Auto-detect and load a document (PDF or TXT)."""
    if path.endswith(".pdf"):
        return load_pdf_document(path)
    else:
        return load_text_document(path)


def chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    """
    Split text into overlapping chunks.
    Each chunk carries an ID and metadata (start/end char positions).
    Strategy: paragraph-aware splitting — prefer to break at paragraph
    boundaries, fall back to sentence boundaries, then hard-split.
    """
    # Normalise whitespace
    text = re.sub(r"\n{3,}", "\n\n", text.strip())

    paragraphs = text.split("\n\n")
    chunks   = []
    buffer   = ""
    chunk_id = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(buffer) + len(para) + 2 <= chunk_size:
            buffer = (buffer + "\n\n" + para).strip() if buffer else para
        else:
            if buffer:
                chunks.append({
                    "id":   f"chunk_{chunk_id:04d}",
                    "text": buffer,
                    "meta": {"chunk_index": chunk_id, "length": len(buffer)}
                })
                chunk_id += 1
                # keep overlap: last `overlap` chars carry over
                buffer = buffer[-overlap:] + "\n\n" + para if overlap else para
            else:
                # paragraph itself exceeds chunk_size → hard-split
                for i in range(0, len(para), chunk_size - overlap):
                    piece = para[i:i + chunk_size]
                    chunks.append({
                        "id":   f"chunk_{chunk_id:04d}",
                        "text": piece,
                        "meta": {"chunk_index": chunk_id, "length": len(piece)}
                    })
                    chunk_id += 1
                buffer = ""

    if buffer:
        chunks.append({
            "id":   f"chunk_{chunk_id:04d}",
            "text": buffer,
            "meta": {"chunk_index": chunk_id, "length": len(buffer)}
        })

    logger.info(f"Chunked document → {len(chunks)} chunks "
                f"(size≈{chunk_size}, overlap={overlap})")
    return chunks


# ─── ChromaDB ─────────────────────────────────────────────────────────────────

def get_chroma_collection(persist_dir: str = config.CHROMA_PERSIST_DIR,
                          collection_name: str = config.COLLECTION_NAME):
    """Create / open a persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=persist_dir)

    # Default embedding function uses sentence-transformers (all-MiniLM-L6-v2)
    # Falls back to chromadb's built-in ONNX model if torch isn't available
    ef = embedding_functions.DefaultEmbeddingFunction()

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )
    return collection


def ingest_document(path: str = config.KNOWLEDGE_BASE_PATH,
                    force_reingest: bool = False) -> None:
    """
    Full pipeline: load → chunk → embed → store in ChromaDB.
    Skips re-ingestion if collection already has data (unless force=True).
    """
    collection = get_chroma_collection()

    if not force_reingest and collection.count() > 0:
        logger.info(f"Collection already has {collection.count()} chunks. "
                    "Skipping ingestion. Use force_reingest=True to rebuild.")
        return

    logger.info(f"Starting ingestion: {path}")
    raw_text = load_document(path)
    chunks   = chunk_text(raw_text)

    ids       = [c["id"]   for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["meta"] for c in chunks]

    # Upsert in batches of 50 to avoid memory spikes
    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        collection.upsert(
            ids=ids[i:i+batch_size],
            documents=documents[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size]
        )
        logger.info(f"  Stored chunks {i}–{min(i+batch_size, len(chunks))-1}")

    logger.info(f"Ingestion complete. Total chunks stored: {collection.count()}")


if __name__ == "__main__":
    ingest_document(force_reingest=True)
