# Traffic Law Q&A with RAG

A question-answering system over Vietnam's Road Traffic Order and Safety Law (Luật Trật tự, an toàn giao thông đường bộ số 36/2024/QH15). Ask a question in Vietnamese and get an answer based only on the retrieved passages, with the source file and page.

## Features

- Reads a PDF page by page and splits it into overlapping chunks
- Stores embeddings in ChromaDB, with file name and page number kept for each chunk
- Retrieves the most relevant passages for each question
- Answers with Qwen2.5 7B running locally through Ollama
- Tells the user when the document does not contain the answer

## Tech Stack

Python 3.11, PyTorch (CUDA), sentence-transformers, ChromaDB, pypdf, Ollama, Qwen2.5 7B

## Quick Start

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/thisisequal/ev-manual-rag.git
cd ev-manual-rag
python -m venv .venv
```

On Windows PowerShell, activate it with:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install PyTorch first, choosing your CUDA version at pytorch.org. Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Install Ollama, then pull the model:

```bash
ollama pull qwen2.5:7b
```

Put a PDF file in the `data/` folder, then build the index and start the chat:

```bash
python -m app.ingest
python -m app.rag
```

## Example

```
Câu hỏi: Phạm vi điều chỉnh của luật này là gì?
Phạm vi điều chỉnh là quy tắc, phương tiện, người tham gia giao thông đường bộ...
Nguồn: luat-giao-thong.pdf, trang 1
```

## Evaluation

Manual test on the traffic law PDF:

| Question | Result |
|---|---|
| Scope of the law (Điều 1) | Correct |
| Fine for drink driving | Correct that the law has no fine amount; did not mention the prohibition in Điều 9 |

Known limitations: the embedding model is small, so some retrieved passages are only loosely related to the question. Answers depend on how the question is worded.

## Project Structure

- `app/ingest.py`: reads the PDF, chunks the text, builds the index
- `app/rag.py`: retrieves passages and generates the answer
- `data/`: source PDFs (not included in the repo)
- `chroma_db/`: local vector database (generated)

## Notes

The law PDF is not included in this repository. Use any public copy of the law and check its content against the source before relying on an answer.

## Author

[thisisequal](https://github.com/thisisequal)