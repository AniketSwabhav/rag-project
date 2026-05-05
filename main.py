import os
import shutil
from fastapi import FastAPI, UploadFile, File, Form
from dotenv import load_dotenv
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

import requests

load_dotenv()

app = FastAPI()

QDRANT_URL = os.getenv("QDRANT_URL")
COLLECTION = os.getenv("COLLECTION_NAME")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
LLM_MODEL = os.getenv("CLAUDE_MODEL")

embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

# ─────────────────────────────────────────────
# 1. Upload PDF API
# ─────────────────────────────────────────────
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    upload_dir = Path("uploads")
    upload_dir.mkdir(exist_ok=True)

    file_path = upload_dir / file.filename

    # Save file
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Load PDF
    loader = PyPDFLoader(str(file_path))
    docs = loader.load()

    # Split
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=400
    )
    chunks = splitter.split_documents(docs)

    # Store in Qdrant
    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embedding_model,
        url=QDRANT_URL,
        collection_name=COLLECTION
    )

    return {
        "message": "PDF uploaded and indexed successfully",
        "chunks": len(chunks)
    }


# ─────────────────────────────────────────────
# 2. Ask Question API
# ─────────────────────────────────────────────
@app.post("/ask")
async def ask_question(query: str = Form(...)):

    vector_db = QdrantVectorStore.from_existing_collection(
        url=QDRANT_URL,
        collection_name=COLLECTION,
        embedding=embedding_model
    )

    results = vector_db.similarity_search(query, k=4)

    context = "\n\n".join([
        f"[Page {r.metadata.get('page_label', 'N/A')}]\n{r.page_content}"
        for r in results
    ])

    prompt = f"""
You are a precise AI assistant.

Rules:
- Answer ONLY from the provided context
- If not found, say "Not found in document"
- Mention page number

Context:
{context}

User Question:
{query}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    answer = response.json()["response"]

    return {
        "answer": answer,
        "sources": [r.metadata.get("page_label") for r in results]
    }