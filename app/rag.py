import chromadb
import ollama
import torch
from sentence_transformers import SentenceTransformer

from app.ingest import EMBED_MODEL

LLM_MODEL = "qwen2.5:7b"
SYSTEM_PROMPT = (
    "Bạn là trợ lý hỏi đáp về luật giao thông. Chỉ trả lời dựa trên các đoạn tài liệu được cung cấp. "
    "Nếu tài liệu không đủ thông tin, hãy nói rõ là không tìm thấy. "
    "Khi trích dẫn, chỉ dùng đúng [file, trang] xuất hiện trong đoạn tài liệu, không tự tạo số trang khác."
)

class RagPipeline:
    def __init__(self, db_dir: str = "chroma_db"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(EMBED_MODEL, device=device)
        client = chromadb.PersistentClient(path=db_dir)
        self.collection = client.get_collection("documents")

    def ask(self, question: str, top_k: int = 8) -> dict:
        q_emb = self.embedder.encode(f"query: {question}", normalize_embeddings=True)
        hits = self.collection.query(
            query_embeddings=[q_emb.tolist()], n_results=top_k
        )

        docs = hits["documents"][0]
        metas = hits["metadatas"][0]
        context = "\n\n".join(
            f"[{m['source']}, trang {m['page']}]\n{d}" for d, m in zip(docs, metas)
        )

        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Tài liệu:\n{context}\n\nCâu hỏi: {question}",
                },
            ],
        )
        return {
            "answer": response["message"]["content"],
            "sources": [{"file": m["source"], "page": m["page"]} for m in metas],
        }


if __name__ == "__main__":
    rag = RagPipeline()
    while True:
        q = input("\nCâu hỏi (Enter để thoát): ").strip()
        if not q:
            break
        result = rag.ask(q)
        print("\n" + result["answer"])
        print("\nNguồn đã truy xuất:")
        seen = set()
        for s in result["sources"]:
            key = (s["file"], s["page"])
            if key not in seen:
                seen.add(key)
                print(f"- {s['file']}, trang {s['page']}")