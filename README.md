# Deep Research AI Bot

An AI-powered research assistant that automates data collection, storage, embedding, and question answering using Retrieval-Augmented Generation (RAG).

Built with FastAPI, n8n workflows, PostgreSQL, ChromaDB, and Hugging Face models.

---

## Features

* Automated research via n8n workflows
* Scheduled workflows using cron jobs (deployed on Render)
* Stores scraped data in PostgreSQL
* Smart chunking and embeddings using SentenceTransformers
* Fast similarity search with ChromaDB
* Context-aware answers using LLM (Qwen2.5)
* REST API with FastAPI
* Source tracking and confidence scoring

---

## Architecture

```
User → FastAPI → n8n (Render Deployment) → Scraped Data
                         ↓
                  PostgreSQL (storage)
                         ↓
                 Chunking + Embeddings
                         ↓
                    ChromaDB (vector DB)
                         ↓
                     LLM (RAG)
                         ↓
                     Final Answer
```

---

## Tech Stack

* Backend: FastAPI
* Workflow Automation: n8n (deployed on Render)
* Scheduling: Cron jobs via n8n
* Database: PostgreSQL
* Vector Database: ChromaDB
* Embeddings: sentence-transformers/all-MiniLM-L6-v2
* LLM: Qwen/Qwen2.5-0.5B-Instruct
* Deployment:

  * FastAPI: Hugging Face Spaces
  * n8n: Render

---

## API Endpoints

### POST /research

**Request Body:**

```json
{
  "topic": "machine learning",
  "limit": 3
}
```

**Description:**

* Calls n8n webhook (hosted on Render)
* Fetches and processes research data
* Stores results in PostgreSQL
* Generates embeddings for retrieval

---

### POST /chat

**Request Body:**

```json
{
  "question": "What is machine learning?"
}
```

**Description:**

* Retrieves relevant chunks from ChromaDB
* Sends context to LLM
* Returns grounded answer with sources

---

### GET /data

Fetch all stored research data grouped by topic.

---

### GET /sync

Sync missing embeddings to ChromaDB.

---

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/doragacharlalizy/ai-research-assistant
cd ai-research-assistant
```

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Environment Variables

Create a `.env` file:

```
N8N_WEBHOOK_URL=your_render_n8n_webhook_url
DATABASE_URL=your_postgres_url
HF_API_TOKEN=your_huggingface_token
```

---

### 4. Run the application

```bash
uvicorn app:app --host 0.0.0.0 --port 7860
```

---

## n8n Workflow Setup (Render)

* Deploy n8n on Render using Docker or Web Service
* Configure webhook endpoint for research automation
* Add cron node inside n8n for scheduled data collection
* Ensure workflow returns data in the required format:

```json
{
  "data": [
    {
      "content": "...",
      "source_url": "..."
    }
  ]
}
```
## Important Notes

* n8n is deployed on Render to ensure reliable 24/7 execution
* Hugging Face Spaces is used only for the FastAPI application
* Ensure webhook URL is publicly accessible
* ChromaDB persistence depends on deployment configuration

---

## Future Improvements

* Streaming responses
* Improved ranking with rerankers
* Frontend dashboard
* Multi-user support
* Async pipeline optimization

---

## Use Cases

* Research automation
* Knowledge assistants
* AI-powered note systems
* Domain-specific Q&A bots
