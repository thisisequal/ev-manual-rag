from pathlib import Path

import chromadb
import torch
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "intfloat/multilingual-e5-small"
CHUNK_SIZE = 800
OVERLAP = 100


def chunk_text(text: str) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - OVERLAP
    return [c.strip() for c in chunks if c.strip()]


def build_index(data_dir: str = "data", db_dir: str = "chroma_db") -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(EMBED_MODEL, device=device)
    client = chromadb.PersistentClient(path=db_dir)
    collection = client.get_or_create_collection("documents")

    ids, docs, metas = [], [], []
    for pdf in Path(data_dir).glob("*.pdf"):
        reader = PdfReader(pdf)
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for i, chunk in enumerate(chunk_text(text)):
                ids.append(f"{pdf.stem}-p{page_no}-c{i}")
                docs.append(chunk)
                metas.append({"source": pdf.name, "page": page_no})

    if not docs:
        raise SystemExit("Không tìm thấy nội dung PDF trong thư mục data/")

    embeddings = model.encode(
        [f"passage: {d}" for d in docs], normalize_embeddings=True
    )
    collection.upsert(
        ids=ids,
        documents=docs,
        metadatas=metas,
        embeddings=embeddings.tolist(),
    )
    return len(ids)


if __name__ == "__main__":
    print(f"Indexed {build_index()} chunks")