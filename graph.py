"""
graph.py — LangGraph Workflow Orchestration
Defines the graph state, nodes, conditional edges, and compiled workflow.
"""

import logging
from typing import TypedDict, Optional, Literal
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

import config
import hitl as hitl_module
from retriever import Retriever

logger = logging.getLogger(__name__)

# ─── State Schema ─────────────────────────────────────────────────────────────

class GraphState(TypedDict):
    """
    Shared state object passed between all graph nodes.
    Each node reads from and writes to this dict.
    """
    query:            str                      # original user query
    intent:           Optional[str]            # detected intent label
    retrieval_chunks: Optional[list[str]]      # retrieved context chunks
    retrieval_confident: Optional[bool]        # whether retrieval scored well
    answer:           Optional[str]            # final answer to user
    escalated:        Optional[bool]           # True if HITL triggered
    escalation_reason: Optional[str]           # why it was escalated
    escalation_id:    Optional[str]            # ID for the escalation record
    session_id:       str                      # conversation session ID
    interactive:      bool                     # CLI interactive mode flag


# ─── LLM Setup ────────────────────────────────────────────────────────────────

def get_llm() -> ChatGroq:
    return ChatGroq(
        api_key=config.GROQ_API_KEY,
        model=config.GROQ_MODEL,
        temperature=0.2,
        max_tokens=1024
    )


# ─── Node: Intent Detection ───────────────────────────────────────────────────

def node_detect_intent(state: GraphState) -> GraphState:
    """
    Node 1 — Classify the user's intent using the LLM.
    Intent categories: general_faq | billing | technical | complaint |
                       account | security | escalation_request | other
    """
    query = state["query"]
    logger.info(f"[NODE] detect_intent — query: '{query[:60]}'")

    llm = get_llm()
    prompt = f"""Classify the following customer support query into exactly one of these intent categories:
general_faq | billing | technical | complaint | account | security | escalation_request | other

Respond with ONLY the category label, nothing else.

Query: {query}"""

    try:
        response  = llm.invoke([HumanMessage(content=prompt)])
        intent    = response.content.strip().lower().replace(" ", "_")
        # Sanitise — fall back to 'other' if unexpected label
        valid = {"general_faq", "billing", "technical", "complaint",
                 "account", "security", "escalation_request", "other"}
        intent = intent if intent in valid else "other"
    except Exception as e:
        logger.error(f"Intent detection failed: {e}")
        intent = "other"

    logger.info(f"[NODE] detect_intent → intent='{intent}'")
    return {**state, "intent": intent}


# ─── Node: Retrieve Context ───────────────────────────────────────────────────

def node_retrieve(state: GraphState) -> GraphState:
    """
    Node 2 — Retrieve relevant chunks from ChromaDB.
    Sets retrieval_chunks and retrieval_confident on state.
    """
    query = state["query"]
    logger.info(f"[NODE] retrieve — query: '{query[:60]}'")

    retriever = Retriever()
    result    = retriever.retrieve(query)

    logger.info(f"[NODE] retrieve → {len(result.chunks)} chunks, "
                f"confident={result.is_confident}")
    return {
        **state,
        "retrieval_chunks":    result.chunks,
        "retrieval_confident": result.is_confident
    }


# ─── Node: Check Escalation ───────────────────────────────────────────────────

def node_check_escalation(state: GraphState) -> GraphState:
    """
    Node 3 — Decide whether to escalate to a human agent.
    Writes escalated, escalation_reason, and escalation_id to state.
    """
    query     = state["query"]
    intent    = state.get("intent", "other")
    confident = state.get("retrieval_confident", False)

    should_escalate, reason = hitl_module.requires_escalation(
        query, confident, intent
    )

    if should_escalate:
        record = hitl_module.create_escalation_record(
            query, reason, state.get("session_id", "default")
        )
        hitl_module.log_escalation(record)
        logger.info(f"[NODE] check_escalation → ESCALATE ({reason})")
        return {
            **state,
            "escalated":        True,
            "escalation_reason": reason,
            "escalation_id":    record["id"]
        }

    logger.info("[NODE] check_escalation → proceed to answer generation")
    return {**state, "escalated": False, "escalation_reason": ""}


# ─── Node: Generate Answer ────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful, friendly customer support assistant for TechCorp.
Answer the user's question using ONLY the provided knowledge base context.
If the context does not contain enough information, say so politely and suggest contacting support.
Keep answers concise, accurate, and professional.
Do NOT make up information not present in the context."""

def node_generate_answer(state: GraphState) -> GraphState:
    """
    Node 4a — Generate an AI answer using retrieved context + Groq LLM.
    """
    query   = state["query"]
    chunks  = state.get("retrieval_chunks", [])
    context = "\n\n---\n\n".join(chunks) if chunks else "No context available."

    logger.info(f"[NODE] generate_answer — context_len={len(context)}")

    llm = get_llm()
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}")
    ]

    try:
        response = llm.invoke(messages)
        answer   = response.content.strip()
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        answer = ("I'm sorry, I encountered an error generating your answer. "
                  "Please try again or contact support@techcorp.com.")

    logger.info(f"[NODE] generate_answer → answer_len={len(answer)}")
    return {**state, "answer": answer}


# ─── Node: Handle Escalation ──────────────────────────────────────────────────

def node_handle_escalation(state: GraphState) -> GraphState:
    """
    Node 4b — Handle an escalated query.
    In interactive mode → prompts human agent for input.
    In non-interactive mode → returns canned escalation message.
    """
    query   = state["query"]
    reason  = state.get("escalation_reason", "Unspecified")
    esc_id  = state.get("escalation_id", "N/A")
    interactive = state.get("interactive", False)

    logger.info(f"[NODE] handle_escalation — id={esc_id}, reason={reason}")

    if interactive:
        human_response = hitl_module.simulate_human_response(query, reason)
        # Persist resolution
        hitl_module.resolve_escalation(esc_id, human_response)
    else:
        human_response = hitl_module.auto_escalation_response(query, reason)

    answer = (
        f"[Escalation ID: {esc_id}]\n\n{human_response}"
    )
    return {**state, "answer": answer}


# ─── Conditional Router ───────────────────────────────────────────────────────

def router_after_escalation_check(
    state: GraphState
) -> Literal["generate_answer", "handle_escalation"]:
    """
    Conditional edge after node_check_escalation.
    Routes to answer generation OR human escalation.
    """
    return "handle_escalation" if state.get("escalated") else "generate_answer"


# ─── Graph Construction ───────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Assemble the LangGraph workflow.

    Flow:
        detect_intent
             ↓
          retrieve
             ↓
      check_escalation
         ↙          ↘
    generate_answer  handle_escalation
         ↓                  ↓
        END                END
    """
    graph = StateGraph(GraphState)

    # Register nodes
    graph.add_node("detect_intent",      node_detect_intent)
    graph.add_node("retrieve",           node_retrieve)
    graph.add_node("check_escalation",   node_check_escalation)
    graph.add_node("generate_answer",    node_generate_answer)
    graph.add_node("handle_escalation",  node_handle_escalation)

    # Define edges
    graph.set_entry_point("detect_intent")
    graph.add_edge("detect_intent",    "retrieve")
    graph.add_edge("retrieve",         "check_escalation")

    # Conditional branch
    graph.add_conditional_edges(
        "check_escalation",
        router_after_escalation_check,
        {
            "generate_answer":   "generate_answer",
            "handle_escalation": "handle_escalation"
        }
    )

    graph.add_edge("generate_answer",   END)
    graph.add_edge("handle_escalation", END)

    return graph.compile()


# ─── Public API ───────────────────────────────────────────────────────────────

def run_query(query: str, session_id: str = "default",
              interactive: bool = False) -> dict:
    """
    Execute the full RAG workflow for a single user query.

    Args:
        query:       User's question.
        session_id:  Unique conversation/session identifier.
        interactive: If True, HITL will prompt for human input in CLI.

    Returns:
        Final GraphState dict with `answer`, `intent`, `escalated`, etc.
    """
    app = build_graph()

    initial_state: GraphState = {
        "query":             query,
        "intent":            None,
        "retrieval_chunks":  None,
        "retrieval_confident": None,
        "answer":            None,
        "escalated":         None,
        "escalation_reason": None,
        "escalation_id":     None,
        "session_id":        session_id,
        "interactive":       interactive
    }

    final_state = app.invoke(initial_state)
    return final_state
