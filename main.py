from fastapi import FastAPI, Header, HTTPException, Depends
from rag import load_chunks_from_db, embed_query , get_source_files_for_modules, retrieve_top_k ,build_prompt , ask_openai  # import from rag.py
from pydantic import BaseModel
import json
import sqlite3
import os
import logging
import atexit
from apscheduler.schedulers.background import BackgroundScheduler

#load_dotenv()
INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY")

# Path to the SQLite file holding chunks (baked at build) + sessions/messages (runtime).
# At runtime inside the container this is /app/data/chat.db (a persistent volume).
# When running locally outside Docker, defaults to ./chat.db.
DB_PATH = os.getenv("DB_PATH", "chat.db")

DAILY_MESSAGE_LIMIT = 30

# ── Logging setup ─────────────────────────────────────────────────────────────
import sys

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

# Log to file
file_handler = logging.FileHandler("chatbot.log")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# Log to stdout (visible in Docker Desktop)
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)

#Initialize the app
app = FastAPI()

# ── Scheduled cleanup: runs every 30 days, deletes records older than 3 months ─
def run_cleanup():
    logger.info("Scheduled cleanup started: deleting records older than 3 months.")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM messages WHERE datetime(created_at) < datetime('now', '-3 months')")
    cursor.execute("DELETE FROM sessions WHERE datetime(created_at) < datetime('now', '-3 months')")
    conn.commit()
    conn.close()
    logger.info("Scheduled cleanup completed.")

scheduler = BackgroundScheduler()
scheduler.add_job(run_cleanup, 'interval', days=30)
scheduler.start()
atexit.register(lambda: scheduler.shutdown())


#Where users' sessions live
session_store = {}

#Chunks loaded from the DB
all_chunks = []


#System Prompt (How they AI is programmed)
SYSTEM_INSTRUCTIONS = """You are a professional assistant for company documentation and module questions.
You answer strictly based  on the documentation provided to you.

Rules:
- Only use information from the provided documentation to answer.
- If the answer is not in the documentation, say: "I could not find this information in the available documentation."
- Do not make up information or use outside knowledge.
- Be concise and professional.
- If a question is ambiguous, ask for clarification before answering."""


def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != INTERNAL_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


#On startup of the API app load the chunks from the DB
@app.on_event("startup")
async def startup():
    global all_chunks
    all_chunks = load_chunks_from_db(DB_PATH)
    logger.info("Startup: chunks loaded from DB.")


#Model to validate the request that comes from C#
class AskRequest(BaseModel):
    user_id: int
    session_id: int
    question: str
    module_names: list[str]
    openai_api_key: str


#Endpoint /ask -> Where users land when they ask questions
@app.post("/ask")
async def ask(request: AskRequest, api_key: str = Depends(verify_api_key)): # Pass it through the model
    # Sanitize and validate question
    question = request.question.strip()
    if len(question) > 500:
        raise HTTPException(status_code=400, detail="Question too long (max 500 characters)")

    # Check daily message limit
    conn_limit = sqlite3.connect(DB_PATH)
    cursor_limit = conn_limit.cursor()
    cursor_limit.execute(
        "SELECT COUNT(*) FROM messages WHERE user_id = ? AND role = 'user' AND date(created_at) = date('now')",
        (request.user_id,)
    )
    daily_count = cursor_limit.fetchone()[0]
    conn_limit.close()
    if daily_count >= DAILY_MESSAGE_LIMIT:
        logger.warning(f"User {request.user_id} exceeded daily limit ({DAILY_MESSAGE_LIMIT} messages/day).")
        raise HTTPException(status_code=429, detail="Daily message limit reached. Please try again tomorrow.")

    logger.info(f"User {request.user_id} | Session {request.session_id} | Modules {request.module_names} | Question: {question[:80]}")

    #Functions to go from raw question to answer (through embeding , cosine, topchunks, actualpdfs, calltoopenAI)
    rows = None
    if request.session_id in session_store:
        session_history = session_store[request.session_id]  # already in memory
    else:
        # not in memory — check DB (crash recovery or new session)
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT role, content FROM messages WHERE session_id = ? ORDER BY created_at", (request.session_id,))
        rows = cursor.fetchall()
        conn.close()
        session_store[request.session_id] = [{"role": row[0], "content": row[1]} for row in rows]
        session_history = session_store[request.session_id]


    source_files = get_source_files_for_modules(request.module_names, DB_PATH)
    query_vector = embed_query(question, request.openai_api_key)
    top_chunks = retrieve_top_k(query_vector, all_chunks, source_files)
    if not top_chunks:
        answer = "I could not find this information in the available documentation."
        logger.info(f"User {request.user_id} | Session {request.session_id} | No chunks found for modules {request.module_names}. Fallback response sent.")
    else:
        messages = build_prompt(question, top_chunks , session_history , SYSTEM_INSTRUCTIONS)
        answer = ask_openai(messages, request.openai_api_key)
        logger.info(f"User {request.user_id} | Session {request.session_id} | Answer generated (length: {len(answer)}).")
    #Hold in memory
    session_store[request.session_id].append({"role": "user", "content": question})
    session_store[request.session_id].append({"role": "assistant", "content": answer})

    #DB Writing

    #Insert into Sessions when its the first message
    is_new_session = rows is not None and len(rows) == 0  # True if no messages found in DB # Look at else block beggining of the function
    if is_new_session:

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
                """
                INSERT INTO sessions (sessionID, user_id, title, modulename)
                VALUES (?, ?, ?, ?)
                """,
                (request.session_id, request.user_id, question[:80], json.dumps(request.module_names))
            )
        conn.commit()
        conn.close()

    #Insert into messages (user + assistant in one connection)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO messages (user_id, session_id, role, content) VALUES (?,?,?,?)""",
        (request.user_id, request.session_id, "user", question)
    )
    cursor.execute(
        """
        INSERT INTO messages (user_id, session_id, role, content) VALUES (?,?,?,?)""",
        (request.user_id, request.session_id, "assistant", answer)
    )
    conn.commit()
    conn.close()

    return {"answer": answer}



@app.get("/history/{user_id}")
async def get_history(user_id: int,api_key: str = Depends(verify_api_key)):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT sessionID, title, modulename, created_at FROM sessions WHERE user_id = ?""", (user_id,)
    )
    sessions = cursor.fetchall()
    results = []
    for session in sessions:
        session_id, title, modulename, created_at = session
        cursor.execute(
            """SELECT role, content, created_at FROM messages WHERE session_id = ? ORDER BY created_at""",
            (session_id,)
        )
        messages = cursor.fetchall()

        results.append({
        "session_id": session_id,
        "title": title,
        "modulename": json.loads(modulename),   # convert '["ERM"]' back to ["ERM"]
        "created_at": created_at,
        "messages": [
            {"role": row[0], "content": row[1], "created_at": row[2]}
            for row in messages
        ]
        })
    conn.close()

    return results



# Cleanup is now handled automatically by the scheduler (runs every 30 days, deletes records older than 3 months)
