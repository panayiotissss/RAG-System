import os
import glob
import fitz
import re #regex
import sqlite3
import json
from openai import OpenAI
from dotenv import load_dotenv

# Default DB path — picks up DB_PATH env var at import time.
# At image build time, Dockerfile sets DB_PATH=/app/chat.db.starter.
_DEFAULT_DB_PATH = os.getenv("DB_PATH", "chat.db")


#Read Pdfs
def read_pdf(path:str):
    # Find all PDF files recursively
    all_paths = glob.glob(os.path.join(path, "**", "*.pdf"), recursive=True)
    if all_paths == []:
        print("Wrong file path")
        return []


    documents = []
    for pdf_path in all_paths:
        # Open the PDF
        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print("Caught:", e)
            continue

        # Extract text from all pages
        full_text = ""
        try:
            for page in doc:
                full_text += page.get_text()


            # Close the document
            documents.append({
            'filename': os.path.basename(pdf_path),
            'full_path': pdf_path,
            'text': full_text,
            'page_count': len(doc),
            'status': 'success'
            })

        except Exception as e:
            print("Caught", e)
            documents.append({
                'filename': os.path.basename(pdf_path),
                'full_path': pdf_path,
                'text': full_text,
                'page_count': len(doc),
                "status":"failed"})

        finally:  doc.close()

    return documents



# #Chucking
def chunker(documents:list , chunk_size : int = 1000 , overlap : int = 200):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    all_chunks = []

    for document in documents:
        if document.get('status') != 'success':
            continue

        text = document['text']
        if not text or not text.strip():
            continue

        sentences = re.split(r'(?<=[.!?])\s+', text)  # Split into sentences

        doc_chunks = []  # Chunks for this document
        current_chunk = ""


        for sentence in sentences:
            if len(current_chunk) + len(sentence) > chunk_size:
                if current_chunk.strip():
                    doc_chunks.append(current_chunk)
                overlap_text = current_chunk[-overlap:]  # Last 200 chars
                current_chunk = overlap_text + sentence + " " # Start new chunk with this sentence

            else:
                current_chunk += sentence + " "

        if current_chunk.strip():  # If not empty
            doc_chunks.append(current_chunk)


        for chunk_index, chunk_text in enumerate(doc_chunks):
            all_chunks.append({'text': chunk_text,
                            'source_file': document['filename'],
                            'chunk_index': chunk_index + 1,
                            'total_chunks': len(doc_chunks)})

    return all_chunks



#Embemdings
def embed_chunks_openai(chunks, client, model="text-embedding-3-small"):
    texts = []
    for chunk in chunks:
        texts.append(chunk["text"])
    response = client.embeddings.create(
        model=model,
        input=texts
    )

    embedded_chunks = []
    for chunk, item in zip(chunks, response.data):
        embedded_chunks.append({
            **chunk,
            "embedding": item.embedding
        })

    return embedded_chunks


#Storing Embeddings to vectorDB


#Create SQL db and tables if they dont exist
def init_db(db_path=_DEFAULT_DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            chunkID INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            total_chunks INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding_json TEXT NOT NULL
        )
    """)

    # Maps module names (as sent by C#) to source PDF filenames in the chunks table.
    # Populate this manually when adding a new PDF.
    # One module_name can map to multiple source_files if needed.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS modules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            module_name TEXT NOT NULL,
            source_file TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            sessionID INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            title TEXT,
            modulename TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            messageID INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            session_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES sessions(sessionID)
        )
    """)

    conn.commit()
    conn.close()


# Step 1 test: create the .db file + table
# init_db("chat.db")
# print("DB initialized: chat.db")



#Step 2
def save_embeddings_to_db(embedded_chunks, db_path=_DEFAULT_DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    for chunk in embedded_chunks:
        source_file = chunk["source_file"]
        chunk_index = chunk["chunk_index"]
        total_chunks = chunk["total_chunks"]
        text = chunk["text"]
        embedding_json = json.dumps(chunk["embedding"])

        cursor.execute(
            """
            INSERT INTO chunks (source_file, chunk_index, total_chunks, text, embedding_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (source_file, chunk_index, total_chunks, text, embedding_json)
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    load_dotenv()
    client = OpenAI()
    documents = read_pdf("./docs")
    chunks = chunker(documents)
    embedded_chunks = embed_chunks_openai(chunks, client)
    init_db()
    save_embeddings_to_db(embedded_chunks)
