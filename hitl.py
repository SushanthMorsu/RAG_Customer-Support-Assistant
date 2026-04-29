"""
hitl.py — Human-in-the-Loop (HITL) Escalation Module
Manages detection, logging, and resolution of escalated queries.
"""

import logging
import json
import os
from datetime import datetime, timezone
from typing import Optional
import config

logger = logging.getLogger(__name__)

ESCALATION_LOG_FILE = "escalation_log.json"


# ─── Escalation Detection ─────────────────────────────────────────────────────

def requires_escalation(query: str, retrieval_confident: bool,
                         intent: str) -> tuple[bool, str]:
    """
    Determine whether a query requires human escalation.

    Rules (in priority order):
    1. Query contains hard-escalation keywords.
    2. Retrieval confidence is too low (no good match in KB).
    3. Intent is flagged as 'complex' or 'complaint'.

    Returns:
        (should_escalate: bool, reason: str)
    """
    query_lower = query.lower()

    # Rule 1 — keyword-based hard escalation
    for kw in config.ESCALATION_KEYWORDS:
        if kw in query_lower:
            return True, f"Keyword match: '{kw}'"

    # Rule 2 — low retrieval confidence
    if not retrieval_confident:
        return True, "Low retrieval confidence — no relevant KB content found"

    # Rule 3 — complex intent
    if intent in ("complaint", "legal", "billing_dispute", "complex"):
        return True, f"High-complexity intent detected: '{intent}'"

    return False, ""


# ─── Escalation Record ────────────────────────────────────────────────────────

def create_escalation_record(query: str, reason: str,
                              session_id: str = "default") -> dict:
    """Build an escalation record dictionary."""
    return {
        "id":         f"ESC-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')[:18]}",
        "session_id": session_id,
        "timestamp":  datetime.now(timezone.utc).isoformat(),
        "query":      query,
        "reason":     reason,
        "status":     "pending",       # pending | resolved | closed
        "resolution": None,
        "agent_id":   None
    }


def log_escalation(record: dict) -> None:
    """Persist the escalation record to a JSON log file."""
    records = []
    if os.path.exists(ESCALATION_LOG_FILE):
        with open(ESCALATION_LOG_FILE, "r") as f:
            try:
                records = json.load(f)
            except json.JSONDecodeError:
                records = []

    records.append(record)
    with open(ESCALATION_LOG_FILE, "w") as f:
        json.dump(records, f, indent=2)

    logger.info(f"Escalation logged: {record['id']} — {record['reason']}")


def resolve_escalation(escalation_id: str, agent_response: str,
                        agent_id: str = "agent_001") -> Optional[dict]:
    """
    Mark an escalation as resolved and record the human agent's response.
    Returns the updated record, or None if ID not found.
    """
    if not os.path.exists(ESCALATION_LOG_FILE):
        return None

    with open(ESCALATION_LOG_FILE, "r") as f:
        records = json.load(f)

    for rec in records:
        if rec["id"] == escalation_id:
            rec["status"]     = "resolved"
            rec["resolution"] = agent_response
            rec["agent_id"]   = agent_id
            rec["resolved_at"] = datetime.now(timezone.utc).isoformat()
            break
    else:
        return None

    with open(ESCALATION_LOG_FILE, "w") as f:
        json.dump(records, f, indent=2)

    return rec


# ─── Simulated Human Response (CLI Demo) ─────────────────────────────────────

def simulate_human_response(query: str, reason: str) -> str:
    """
    In a real system this would pause and wait for a human agent.
    In this CLI demo, it prompts the operator to type a response.
    """
    print("\n" + "="*60)
    print("🚨  HITL ESCALATION — HUMAN AGENT REQUIRED")
    print("="*60)
    print(f"User query : {query}")
    print(f"Reason     : {reason}")
    print("─"*60)
    print("Please type the resolution response below, then press Enter.")
    print("(Press Enter twice to submit multi-line responses)")
    print("─"*60)

    lines = []
    while True:
        line = input()
        if line == "" and lines:
            break
        lines.append(line)

    response = "\n".join(lines)
    return response or "Your query has been escalated to our support team. A specialist will contact you within 2 hours."


# ─── Auto-Response for Non-Interactive Mode ────────────────────────────────────

def auto_escalation_response(query: str, reason: str) -> str:
    """
    Returns a canned escalation message for non-interactive / automated mode.
    """
    return (
        "Thank you for reaching out. Your query has been escalated to our "
        "specialist support team.\n\n"
        f"Escalation reason: {reason}\n\n"
        "A human agent will contact you within:\n"
        "  • 4 hours (Professional plan)\n"
        "  • 2 hours (Enterprise plan)\n\n"
        "Your escalation reference ID will be shared via email. "
        "You can also reach us directly at support@techcorp.com or "
        "+1-800-TECHCORP."
    )
