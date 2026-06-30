import os
import sqlite3
import json
from openai import OpenAI, RateLimitError
#from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

#load_dotenv()
#client = OpenAI()

# Default DB path — picks up DB_PATH env var at import time.
# At runtime inside Docker, entrypoint.sh sets DB_PATH=/app/data/chat.db.
# Outside Docker (local dev), defaults to ./chat.db.
_DEFAULT_DB_PATH = os.getenv("DB_PATH", "chat.db")


# ── Startup: load all chunks from DB into memory once ────────────────────────
def load_chunks_from_db(db_path=_DEFAULT_DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT source_file, chunk_index, total_chunks, text, embedding_json FROM chunks")
    rows = cursor.fetchall()
    conn.close()

    chunks = []
    for source_file, chunk_index, total_chunks, text, embedding_json in rows:
        chunks.append({
            "source_file": source_file,
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "text": text,
            "embedding": json.loads(embedding_json)
        })

    return chunks


#Embed User's question
def embed_query(question: str, api_key: str, model="text-embedding-3-small") -> list:
    response = OpenAI(api_key=api_key).embeddings.create(
        model=model,
        input=[question]
    )
    return response.data[0].embedding


#Cosine similarity between two vectors
def cosine_similarity(vec1: list, vec2: list) -> float:
    dot = sum(a * b for a, b in zip(vec1, vec2))
    mag1 = sum(a * a for a in vec1) ** 0.5
    mag2 = sum(b * b for b in vec2) ** 0.5
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)


#Get source_file from module mapping
def get_source_files_for_modules(module_names: list[str], db_path=_DEFAULT_DB_PATH) -> list[str]:
    if not module_names:
        return []

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    placeholders = ",".join("?" for _ in module_names)
    cursor.execute(
        f"SELECT DISTINCT source_file FROM modules WHERE module_name IN ({placeholders})",
        module_names
    )
    rows = cursor.fetchall()
    conn.close()

    return [row[0] for row in rows]


#Get top chunks by allowed modules
def retrieve_top_k(query_vector: list, all_chunks: list, source_files: list[str], k: int = 5) -> list:
    if not source_files:
        return []

    allowed_chunks = []
    for chunk in all_chunks:
        if chunk["source_file"] in source_files:
            allowed_chunks.append(chunk)

    scored = []
    for chunk in allowed_chunks:
        score = cosine_similarity(query_vector, chunk["embedding"])
        scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:k]]

#Build the actual prompt we send to OpenAI
def build_prompt(question: str, top_chunks: list, session_history: list, system_instructions: str) -> list:
    # Build the context block from the retrieved chunks
    context_parts = []
    for chunk in top_chunks:
        context_parts.append(f"[Source: {chunk['source_file']}]\n{chunk['text']}")
    context_block = "\n\n".join(context_parts)

    # System message: instructions + retrieved context
    system_message = {
        "role": "system",
        "content": f"{system_instructions}\n\nRelevant documentation:\n{context_block}"
    }

    # Start with system message, then last 10 messages (5 turns) of history, then the new question
    messages = [system_message] + session_history[-6:] + [{"role": "user", "content": question}]

    return messages

#Send to AI — retries up to 3 times on rate limit errors, waiting 2→4→8 seconds between attempts
@retry(
    retry=retry_if_exception_type(RateLimitError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=8)
)
def ask_openai(messages: list,api_key:str, model="gpt-4o") -> str:
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
        max_tokens=600
    )
    return response.choices[0].message.content
