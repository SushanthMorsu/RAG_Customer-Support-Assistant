# RAG Customer Support Assistant
### Internship Project — LangGraph + ChromaDB + Groq

A production-style Retrieval-Augmented Generation (RAG) system for customer support,
featuring a graph-based workflow, semantic retrieval, and Human-in-the-Loop escalation.

---

## Architecture Overview

```
User Query
    │
    ▼
[detect_intent] ──LLM──► Intent Label
    │
    ▼
[retrieve] ──ChromaDB──► Relevant Chunks
    │
    ▼
[check_escalation] ──Rules──► Escalate? (yes/no)
    │                │
    ▼ no             ▼ yes
[generate_answer]  [handle_escalation]
    │                │
    ▼                ▼
  Answer          HITL Response
```

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Groq API Key
```bash
export GROQ_API_KEY=your_groq_api_key_here
```

### 3. Ingest Knowledge Base
```bash
python main.py --ingest
```
To use your own PDF:
```bash
# Edit config.py → KNOWLEDGE_BASE_PATH = "path/to/your.pdf"
python main.py --ingest
```

### 4. Run the Assistant
```bash
# Interactive chat
python main.py

# Single query
python main.py --query "How do I reset my password?"

# Interactive with HITL prompts for human agents
python main.py --hitl
```

---

## Project Structure

```
rag_support_bot/
├── config.py          # All configuration (model, paths, thresholds)
├── ingest.py          # Document loading + chunking + ChromaDB ingestion
├── retriever.py       # Semantic retrieval layer
├── hitl.py            # Human-in-the-Loop escalation logic
├── graph.py           # LangGraph workflow (nodes, edges, state)
├── main.py            # CLI entry point
├── knowledge_base.txt # Sample knowledge base (replace with your PDF)
├── requirements.txt
└── chroma_db/         # ChromaDB persistent storage (auto-created)
```

---

## Configuration (config.py)

| Parameter              | Default          | Description                              |
|------------------------|------------------|------------------------------------------|
| GROQ_MODEL             | llama-3.3-70b-versatile | Groq model to use                 |
| CHUNK_SIZE             | 500              | Characters per chunk                     |
| CHUNK_OVERLAP          | 100              | Overlap between consecutive chunks      |
| TOP_K_RESULTS          | 4                | Number of chunks retrieved per query    |
| CONFIDENCE_THRESHOLD   | 0.40             | Min cosine similarity to avoid escalate |
| ESCALATION_KEYWORDS    | [see config]     | Hard-escalation trigger words            |

---

## Escalation Logic

A query is escalated to HITL when ANY of these are true:
1. Query contains a keyword from `ESCALATION_KEYWORDS` (refund, fraud, lawsuit, etc.)
2. Retrieval confidence score < `CONFIDENCE_THRESHOLD` (no relevant KB match)
3. LLM-detected intent is `complaint`, `legal`, or `billing_dispute`

Escalations are logged to `escalation_log.json` with full audit trail.

---

## LangGraph Nodes

| Node                | Responsibility                                      |
|---------------------|-----------------------------------------------------|
| detect_intent       | Classify query intent using Groq LLM                |
| retrieve            | Semantic search in ChromaDB                         |
| check_escalation    | Apply escalation rules, log if needed               |
| generate_answer     | RAG answer generation via Groq                      |
| handle_escalation   | Return HITL response (interactive or canned)        |

---

## Sample Queries

```
How do I reset my password?
What is included in the Enterprise plan?
I want a refund for my annual subscription.
My API is returning 429 errors.
How do I enable two-factor authentication?
I think my account has been hacked.
```

---

## Technology Choices

- **Groq (LLaMA-3 70B)** — Ultra-fast inference, high-quality responses
- **ChromaDB** — Lightweight embedded vector DB, no server required
- **LangGraph** — State-machine workflow, clean node/edge separation
- **pypdf** — Lightweight PDF text extraction
