import os
# import anthropic
import requests
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

QDRANT_URL      = os.getenv("QDRANT_URL")
COLLECTION      = os.getenv("COLLECTION_NAME")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
CLAUDE_MODEL    = os.getenv("CLAUDE_MODEL")

assert QDRANT_URL and COLLECTION and EMBEDDING_MODEL and CLAUDE_MODEL, "Missing keys in .env"

# ── 1. Connect to Qdrant ─────────────────────────────────────
embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

vector_db = QdrantVectorStore.from_existing_collection(
    url=QDRANT_URL,
    collection_name=COLLECTION,
    embedding=embedding_model
)

# ── 2. Take user question ─────────────────────────────────────
user_query = input("Ask Something : ")

# ── 3. Find relevant chunks from the PDF ─────────────────────
search_results = vector_db.similarity_search(query=user_query, k=4)

context = "\n\n".join([
    f"Page Content: {r.page_content}\nPage Number: {r.metadata['page_label']}"
    for r in search_results
])

# ── 4. Ask Claude using the retrieved context ─────────────────
system_prompt = f"""
You are a precise AI assistant.

Rules:
- Answer ONLY from the provided context
- If answer is not in context, say "Not found in document"
- Always include page number

Context:
{context}
"""

# client = anthropic.Anthropic()
# message = client.messages.create(
#     model=CLAUDE_MODEL,
#     max_tokens=1024,
#     system=system_prompt,
#     messages=[{"role": "user", "content": user_query}]
# )

# response = next(block.text for block in message.content if block.type == "text")
# print("\n🧠 :", response)

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": CLAUDE_MODEL,  # still using same env var
        "prompt": f"{system_prompt}\n\nUser: {user_query}",
        "stream": False
    }
)

result = response.json()["response"]
print("\n🧠 :", result)