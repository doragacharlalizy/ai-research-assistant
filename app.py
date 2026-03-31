import os
import hashlib
import requests
import psycopg2
import chromadb
from chromadb.config import Settings
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any
from psycopg2.pool import SimpleConnectionPool

# Load environment variables
load_dotenv()

# =========================
# CONFIG
# =========================
HF_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")
DATABASE_URL = os.getenv("DATABASE_URL")

# RAG Configuration
SIMILARITY_THRESHOLD = 0.50
TOP_K_RESULTS = 5
MIN_RELEVANT_CHUNKS = 2
TARGET_WORDS = 150
CHUNK_SIZE = 400
print("Current working dir:", os.getcwd())
print("Templates exists:", os.path.exists("templates"))
print("Templates content:", os.listdir("templates") if os.path.exists("templates") else "No folder")
app = FastAPI()
templates = Jinja2Templates(directory="templates")

# =========================
# POSTGRES
# =========================
try:
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = True
    cursor = conn.cursor()
    # Create table if not exists
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS public.research_documents (
            id SERIAL PRIMARY KEY,
            topic TEXT NOT NULL,
            source_url TEXT NOT NULL UNIQUE,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
except Exception as e:
    raise RuntimeError(f"Failed to connect to PostgreSQL: {e}")

# =========================
# EMBEDDING MODEL
# =========================
try:
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
except Exception as e:
    raise RuntimeError(f"Failed to load embedding model: {e}")

# =========================
# CHROMADB
# =========================
try:
    chroma_client = chromadb.Client(Settings(persist_directory="./chroma_db"))
    collection = chroma_client.get_or_create_collection(
        name="research_collection",
        metadata={"hnsw:space": "cosine"}
    )
except Exception as e:
    raise RuntimeError(f"Failed to initialize ChromaDB: {e}")

# =========================
# LLM
# =========================
try:
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    hf_model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    hf_model.eval()
except Exception as e:
    raise RuntimeError(f"Failed to load model: {e}")

# =========================
# UTILS
# =========================
def generate_id(text):
    return hashlib.md5(text.encode()).hexdigest()

def chunk_text(text, size=CHUNK_SIZE):
    chunks = []
    overlap = 50
    for i in range(0, len(text), size - overlap):
        chunk = text[i:i+size]
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
    return chunks

def calculate_similarity_score(distance):
    return 1 - distance

# =========================
# FRONTEND
# =========================
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )
# =========================
# RESEARCH → STORE + EMBED (UPDATED)
# =========================
@app.post("/research")
def research_store(data: dict):
    print("=== Input to /research ===")
    print(data)

    topic = data.get("topic")
    limit = data.get("limit", 3)

    try:
        response = requests.post(N8N_WEBHOOK_URL, json={"topic": topic, "limit": limit})
        response.raise_for_status()
        results = response.json()
        print("=== Raw n8n response ===")
        print(results)
    except Exception as e:
        return {"error": f"Failed to fetch data from n8n: {e}"}

    normalized = []
    # Check if results is a list and has a 'data' key
    if isinstance(results, list) and len(results) > 0 and "data" in results[0]:
        for item in results[0]["data"]:
            if isinstance(item, dict):
                content = item.get("content", "")
                source_url = item.get("source_url", "unknown")
                if content:  # Only add if content is not empty
                    normalized.append({"content": content, "source_url": source_url})
    elif isinstance(results, dict) and "data" in results:
        for item in results["data"]:
            if isinstance(item, dict):
                content = item.get("content", "")
                source_url = item.get("source_url", "unknown")
                if content:  # Only add if content is not empty
                    normalized.append({"content": content, "source_url": source_url})

    print("=== Normalized data ===")
    print(normalized)

    inserted = 0
    embedded = 0
    seen_urls = set()

    # Return source URLs for frontend display
    sources = []

    for item in normalized:
        content = item["content"]
        source_url = item["source_url"]

        # Skip if URL already processed
        if source_url in seen_urls:
            continue
        seen_urls.add(source_url)

        # Add to sources list for frontend
        sources.append({
            "url": source_url,
            "domain": source_url.split("//")[-1].split("/")[0],
            "status": "scraped"
        })

        # STORE IN POSTGRES (only if not exists)
        try:
            cursor.execute("""
                INSERT INTO public.research_documents (topic, source_url, content)
                VALUES (%s, %s, %s)
                ON CONFLICT (source_url) DO NOTHING
            """, (topic, source_url, content))
            inserted += 1
        except Exception as e:
            print(f"Failed to insert into PostgreSQL: {e}")

        # EMBEDDING
        chunks = chunk_text(content)
        try:
            embeddings = embed_model.encode(chunks).tolist()
        except Exception as e:
            print(f"Failed to embed chunks: {e}")
            continue

        for chunk, embedding in zip(chunks, embeddings):
            doc_id = generate_id(chunk)
            try:
                collection.add(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[chunk],
                    metadatas=[{"topic": topic, "source_url": source_url}]
                )
                embedded += 1
            except Exception as e:
                print(f"Failed to add to ChromaDB: {e}")

    return {
        "status": "completed",
        "inserted": inserted,
        "embedded": embedded,
        "sources": sources  # Return sources for frontend
    }

# =========================
# FETCH DATA
connection_pool = SimpleConnectionPool(
    minconn=1,
    maxconn=10,
    dsn=DATABASE_URL
)

@app.get("/data")
async def fetch_data():
    conn = None
    cursor = None
    try:
        conn = connection_pool.getconn()
        cursor = conn.cursor()
        cursor.execute("SELECT topic, source_url, content FROM public.research_documents")
        rows = cursor.fetchall()
        grouped = await group_by_topic_parallel(rows)
        return grouped
    except Exception as e:
        return {"error": f"Failed to fetch data: {e}"}
    finally:
        if cursor: cursor.close()
        if conn: connection_pool.putconn(conn)


async def group_by_topic_parallel(rows: List[tuple]) -> Dict[str, List[Dict[str, Any]]]:
    def process_chunk(chunk):
        local_grouped = {}
        for topic, source_url, content in chunk:
            local_grouped.setdefault(topic, []).append({"source_url": source_url, "content": content})
        return local_grouped

    chunk_size = max(1, len(rows) // 4)
    chunks = [rows[i:i + chunk_size] for i in range(0, len(rows), chunk_size)]

    with ThreadPoolExecutor() as executor:
        results = list(executor.map(process_chunk, chunks))

    final_grouped = {}
    for result in results:
        for topic, items in result.items():
            final_grouped.setdefault(topic, []).extend(items)

    return final_grouped

# =========================
# SYNC MISSING EMBEDDINGS
# =========================
@app.get("/sync")
def sync_all():
    try:
        cursor.execute("SELECT topic, source_url, content FROM public.research_documents")
        rows = cursor.fetchall()
    except Exception as e:
        return {"error": f"Failed to fetch data: {e}"}

    unique_chunks = {}
    for topic, source_url, content in rows:
        chunks = chunk_text(content)
        for chunk in chunks:
            doc_id = generate_id(chunk)
            if doc_id in unique_chunks:
                continue
            if collection.get(ids=[doc_id])["ids"]:
                continue
            unique_chunks[doc_id] = (chunk, {"topic": topic, "source_url": source_url})

    if not unique_chunks:
        print("=== ChromaDB already up to date ✅ ===")
        return {"status": "ChromaDB already up to date ✅"}

    ids = list(unique_chunks.keys())
    chunks = [v[0] for v in unique_chunks.values()]
    metadatas = [v[1] for v in unique_chunks.values()]

    try:
        embeddings = embed_model.encode(chunks).tolist()
        collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        print("=== Sync completed ===")
        print(f"New embeddings added: {len(ids)}")
        return {"status": "sync completed", "new_embeddings": len(ids)}
    except Exception as e:
        return {"error": f"Failed to sync: {e}"}

# =========================
# CHAT (RAG)
# =========================
@app.post("/chat")
def chat(data: dict):
    print("=== Input to /chat ===")
    print(data)

    question = data.get("question")
    if not question:
        return {"error": "No question provided"}

    try:
        query_embedding = embed_model.encode(question).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K_RESULTS,
            include=["documents", "metadatas", "distances"]
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        print("=== Retrieved documents with distances ===")
        for i, (doc, dist) in enumerate(zip(docs, distances)):
            similarity = calculate_similarity_score(dist)
            print(f"Chunk {i+1} - Similarity: {similarity:.3f} - Preview: {doc[:100]}...")

        relevant_chunks = []
        relevant_sources = set()

        for doc, meta, dist in zip(docs, metas, distances):
            similarity = calculate_similarity_score(dist)
            if similarity >= SIMILARITY_THRESHOLD:
                relevant_chunks.append(doc)
                relevant_sources.add(meta.get("source_url", "unknown"))
                print(f"✓ Chunk passed threshold ({similarity:.3f})")
            else:
                print(f"✗ Chunk rejected - below threshold ({similarity:.3f} < {SIMILARITY_THRESHOLD})")

        if len(relevant_chunks) < MIN_RELEVANT_CHUNKS:
            print(f"=== Insufficient relevant chunks ({len(relevant_chunks)} < {MIN_RELEVANT_CHUNKS}) ===")
            return {
                "answer": "I don't have enough relevant information in my notes to answer this question confidently.",
                "sources": list(relevant_sources),
                "confidence": "low"
            }

        context = "\n\n".join(relevant_chunks)
        print(f"=== Using {len(relevant_chunks)} relevant chunks ===")
        print("=== Context sent to LLM ===")
        print(context[:500] + "..." if len(context) > 500 else context)

        prompt = f"""You are a helpful assistant that answers questions based strictly on the provided notes.

RULES:
1. Answer ONLY using information from the notes below
2. Provide a clear, comprehensive answer of approximately {TARGET_WORDS} words
3. Do not add information not present in the notes
4. If the notes don't fully answer the question, state what information is missing
5. Write complete sentences without cutting off mid-thought

NOTES:
{context}

QUESTION: {question}

ANSWER (approximately {TARGET_WORDS} words):"""

        print("=== Generating answer ===")

        messages = [
            {"role": "system", "content": "You are a helpful assistant that answers questions based strictly on provided notes."},
            {"role": "user", "content": f"Notes:\n{context}\n\nQuestion: {question}\n\nProvide a comprehensive answer based only on these notes (approximately {TARGET_WORDS} words)."}
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer([text], return_tensors="pt")

        with torch.no_grad():
            outputs = hf_model.generate(
                **inputs,
                max_new_tokens=280,
                min_new_tokens=100,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                repetition_penalty=1.15,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        if "assistant" in full_response.lower():
            parts = full_response.split("assistant")
            answer = parts[-1].strip()
        elif question in full_response:
            answer = full_response.split(question)[-1].strip()
        else:
            answer = full_response.strip()

        answer = answer.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()

        sentences = answer.split('.')
        if len(sentences) > 1:
            last_sentence = sentences[-1].strip()
            if len(last_sentence) < 15 or not any(c.isalpha() for c in last_sentence):
                answer = '.'.join(sentences[:-1]) + '.'

        prefixes_to_remove = ["Answer:", "ANSWER:", "Based on the notes,", "According to the notes,"]
        for prefix in prefixes_to_remove:
            if answer.startswith(prefix):
                answer = answer[len(prefix):].strip()

        print("=== Answer from LLM ===")
        print(answer)
        word_count = len(answer.split())
        print(f"=== Answer length: {word_count} words ===")

        return {
            "answer": answer,
            "sources": list(relevant_sources),
            "chunks_used": len(relevant_chunks),
            "word_count": word_count,
            "confidence": "high" if len(relevant_chunks) >= 4 else "medium"
        }

    except Exception as e:
        print(f"=== Error in chat: {e} ===")
        import traceback
        traceback.print_exc()
        return {"error": f"Failed to process chat: {str(e)}"}

# =========================
# AUTO SYNC ON STARTUP
# =========================
@app.on_event("startup")
def startup_sync():
    try:
        print("=== Starting auto-sync ===")
        sync_all()
    except Exception as e:
        print("Sync failed:", e)

# =========================
# RUN
# =========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)