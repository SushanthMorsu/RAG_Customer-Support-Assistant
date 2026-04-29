"""
main.py — RAG Customer Support Assistant — CLI Entry Point
Usage:
    python main.py                        # interactive chat
    python main.py --ingest               # re-ingest knowledge base
    python main.py --query "my question"  # single query (non-interactive)
"""

import os
import sys
import uuid
import logging
import argparse

logging.basicConfig(
    level=logging.WARNING,       # suppress INFO logs in CLI mode
    format="%(levelname)s | %(message)s"
)

import config
from ingest import ingest_document
from graph  import run_query


BANNER = """
╔══════════════════════════════════════════════════════╗
║   TechCorp RAG Customer Support Assistant            ║
║   Powered by Groq (LLaMA-3 70B) + ChromaDB          ║
║   Type 'exit' or 'quit' to end the session           ║
╚══════════════════════════════════════════════════════╝
"""


def ensure_kb_loaded():
    """Ingest knowledge base if not already stored."""
    import chromadb
    from chromadb.utils import embedding_functions
    client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
    ef     = embedding_functions.DefaultEmbeddingFunction()
    col    = client.get_or_create_collection(
                 name=config.COLLECTION_NAME,
                 embedding_function=ef,
                 metadata={"hnsw:space": "cosine"}
             )
    if col.count() == 0:
        print("📚 Knowledge base is empty — ingesting documents...")
        ingest_document()
        print("✅ Knowledge base ready.\n")


def format_response(state: dict) -> str:
    """Pretty-print the final state for the CLI."""
    lines = []
    lines.append(f"\n{'─'*56}")
    lines.append(f"🤖 Intent detected : {state.get('intent', 'unknown')}")
    if state.get("escalated"):
        lines.append(f"🚨 ESCALATED       : {state.get('escalation_reason')}")
        lines.append(f"   Escalation ID   : {state.get('escalation_id')}")
    lines.append(f"{'─'*56}")
    lines.append(state.get("answer", "No answer generated."))
    lines.append(f"{'─'*56}\n")
    return "\n".join(lines)


def run_interactive(session_id: str, interactive_hitl: bool = False):
    """Run the chat loop."""
    print(BANNER)
    ensure_kb_loaded()

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "bye"):
            print("👋 Goodbye!")
            break

        print("⏳ Processing...")
        state = run_query(query, session_id=session_id,
                          interactive=interactive_hitl)
        print(format_response(state))


def run_single_query(query: str):
    """Run a single query and print result."""
    ensure_kb_loaded()
    print(f"\nQuery: {query}")
    state = run_query(query, session_id="cli-single", interactive=False)
    print(format_response(state))


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RAG Customer Support Assistant"
    )
    parser.add_argument("--ingest",  action="store_true",
                        help="Re-ingest the knowledge base")
    parser.add_argument("--query",   type=str, default=None,
                        help="Run a single query (non-interactive)")
    parser.add_argument("--hitl",    action="store_true",
                        help="Enable interactive HITL prompts")
    args = parser.parse_args()

    # Validate API key
    if config.GROQ_API_KEY == "your-groq-api-key-here":
        print("⚠️  Warning: GROQ_API_KEY not set. "
              "Export it as an environment variable:\n"
              "    export GROQ_API_KEY=your_key_here\n")

    if args.ingest:
        print("🔄 Re-ingesting knowledge base...")
        ingest_document(force_reingest=True)
        print("✅ Done.")
        sys.exit(0)

    if args.query:
        run_single_query(args.query)
    else:
        session_id = str(uuid.uuid4())[:8]
        run_interactive(session_id, interactive_hitl=args.hitl)
