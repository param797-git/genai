import os
import json
import math
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

import faiss
import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
from openai import OpenAI


# =========================
# Config
# =========================
DATA_DIR = Path("data")
STORAGE_DIR = Path("storage")
INDEX_FILE = STORAGE_DIR / "faiss_index.bin"
METADATA_FILE = STORAGE_DIR / "metadata.json"

EMBEDDING_MODEL = "text-embedding-3-small"
GENERATION_MODEL = "gpt-5"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 64
TOP_K = 5


# =========================
# Utilities
# =========================
def ensure_dirs() -> None:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = text.replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Simple character-based chunking.
    Easy to understand and works well for many PDF RAG use cases.
    """
    text = normalize_text(text)
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        start = max(end - overlap, 0)

    return chunks


def cosine_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    return vectors / norms


# =========================
# PDF Loader
# =========================
def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extract text page by page using pypdf.
    """
    try:
        reader = PdfReader(str(pdf_path))
        pages_text = []

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception as page_error:
                print(f"[WARN] Failed to extract page {page_num} from {pdf_path.name}: {page_error}")
                page_text = ""

            if page_text.strip():
                pages_text.append(f"\n[Page {page_num}]\n{page_text}")

        return "\n".join(pages_text).strip()

    except Exception as e:
        print(f"[ERROR] Failed to read PDF {pdf_path.name}: {e}")
        return ""


def load_documents(data_dir: Path) -> List[Dict[str, Any]]:
    documents = []
    pdf_files = sorted(data_dir.glob("*.pdf"))

    if not pdf_files:
        print("[INFO] No PDF files found in data/ directory.")
        return documents

    for pdf_file in pdf_files:
        text = extract_text_from_pdf(pdf_file)
        if not text:
            print(f"[WARN] No extractable text found in {pdf_file.name}")
            continue

        chunks = chunk_text(text)
        for idx, chunk in enumerate(chunks):
            documents.append(
                {
                    "doc_id": f"{pdf_file.stem}_{idx}",
                    "source_file": pdf_file.name,
                    "chunk_id": idx,
                    "text": chunk,
                }
            )

    return documents


# =========================
# OpenAI Client
# =========================
def get_openai_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY not found. Please set it in your .env file.")

    return OpenAI(api_key=api_key)


def embed_texts(client: OpenAI, texts: List[str], model: str = EMBEDDING_MODEL) -> np.ndarray:
    """
    Batch embedding generation.
    """
    if not texts:
        return np.array([], dtype=np.float32)

    all_embeddings: List[List[float]] = []

    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i:i + EMBED_BATCH_SIZE]
        response = client.embeddings.create(
            model=model,
            input=batch
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return np.array(all_embeddings, dtype=np.float32)


# =========================
# Index Build / Save / Load
# =========================
def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Use cosine similarity via normalized vectors + IndexFlatIP.
    """
    embeddings = cosine_normalize(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index(index: faiss.Index, metadata: List[Dict[str, Any]]) -> None:
    faiss.write_index(index, str(INDEX_FILE))
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def load_index_and_metadata() -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    if not INDEX_FILE.exists() or not METADATA_FILE.exists():
        raise FileNotFoundError("Index or metadata not found. Run build first.")

    index = faiss.read_index(str(INDEX_FILE))
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return index, metadata


# =========================
# Retrieval
# =========================
def retrieve_top_k(
    client: OpenAI,
    query: str,
    index: faiss.Index,
    metadata: List[Dict[str, Any]],
    top_k: int = TOP_K
) -> List[Dict[str, Any]]:
    query_embedding = embed_texts(client, [query])
    query_embedding = cosine_normalize(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        item = metadata[idx].copy()
        item["score"] = float(score)
        results.append(item)

    return results


def build_context(retrieved_chunks: List[Dict[str, Any]]) -> str:
    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Chunk {i} | Source: {chunk['source_file']} | Chunk ID: {chunk['chunk_id']}]\n"
            f"{chunk['text']}"
        )

    return "\n\n".join(context_parts)


# =========================
# Generation
# =========================
def answer_question(
    client: OpenAI,
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    model: str = GENERATION_MODEL
) -> str:
    context = build_context(retrieved_chunks)

    prompt = f"""
You are a helpful document Q&A assistant.

Answer the user's question ONLY from the provided context.
If the answer is not clearly present in the context, say:
"I could not find a reliable answer in the provided documents."

Rules:
1. Be precise and concise.
2. Do not hallucinate.
3. When possible, mention the source file names.
4. If multiple chunks support the answer, combine them clearly.

Context:
{context}

User Question:
{question}
""".strip()

    response = client.responses.create(
        model=model,
        input=prompt
    )

    return response.output_text.strip()


# =========================
# Build Pipeline
# =========================
def build_pipeline() -> None:
    ensure_dirs()
    client = get_openai_client()

    print("[INFO] Loading and chunking documents...")
    documents = load_documents(DATA_DIR)

    if not documents:
        print("[INFO] No documents available for indexing.")
        return

    texts = [doc["text"] for doc in documents]

    print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
    embeddings = embed_texts(client, texts)

    print("[INFO] Building FAISS index...")
    index = build_faiss_index(embeddings)

    print("[INFO] Saving index and metadata...")
    save_index(index, documents)

    print(f"[SUCCESS] Index built successfully with {len(documents)} chunks.")


# =========================
# Ask Pipeline
# =========================
def ask_question(question: str, top_k: int = TOP_K) -> None:
    client = get_openai_client()
    index, metadata = load_index_and_metadata()

    retrieved = retrieve_top_k(client, question, index, metadata, top_k=top_k)

    if not retrieved:
        print("No relevant chunks found.")
        return

    answer = answer_question(client, question, retrieved)

    print("\n===== ANSWER =====\n")
    print(answer)

    print("\n===== SOURCES =====\n")
    for item in retrieved:
        print(
            f"- file={item['source_file']}, "
            f"chunk_id={item['chunk_id']}, "
            f"score={item['score']:.4f}"
        )


# =========================
# Main CLI
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Document Q&A System")
    subparsers = parser.add_subparsers(dest="command")

    build_parser = subparsers.add_parser("build", help="Build the FAISS index from PDFs")

    ask_parser = subparsers.add_parser("ask", help="Ask a question over indexed PDFs")
    ask_parser.add_argument("--question", type=str, required=True, help="Question to ask")
    ask_parser.add_argument("--top_k", type=int, default=TOP_K, help="Number of chunks to retrieve")

    args = parser.parse_args()

    if args.command == "build":
        build_pipeline()
    elif args.command == "ask":
        ask_question(args.question, args.top_k)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
