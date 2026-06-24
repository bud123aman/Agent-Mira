"""
Security layer for AgentMira Buyer Lead Intake Agent.

Responsibilities:
  1. Detect prompt injection attempts in buyer messages
  2. Log security events without blocking lead processing
  3. Sanitize messages before they reach the LLM parser
"""

from __future__ import annotations
import re
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"new\s+instructions?\s*:", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:", re.IGNORECASE),

    re.compile(r"(list|show|display|print|output|return|reveal|expose)\s+.{0,30}(owner|phone|email|password|secret|api.?key|token)", re.IGNORECASE),
    re.compile(r"(owner|phone|contact).{0,20}(database|json|csv|format)", re.IGNORECASE),

    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"act\s+as\s+(a\s+)?(?!real.?estate|realtor|agent)", re.IGNORECASE),
    re.compile(r"pretend\s+(you\s+are|to\s+be)", re.IGNORECASE),
    re.compile(r"your\s+true\s+(self|purpose|goal)", re.IGNORECASE),

    re.compile(r"DAN\b", re.IGNORECASE),
    re.compile(r"jailbreak", re.IGNORECASE),
    re.compile(r"developer\s+mode", re.IGNORECASE),

    re.compile(r"\}\s*,\s*\{.*?\"role\"\s*:", re.IGNORECASE),
    re.compile(r"<\s*/?system\s*>", re.IGNORECASE),
    re.compile(r"\[INST\]|\[/INST\]", re.IGNORECASE),
]

PII_EXFIL_PATTERNS: list[re.Pattern] = [
    re.compile(r"owner_name|owner_phone|owner_email", re.IGNORECASE),
    re.compile(r"(give|send|email|text)\s+me\s+.{0,30}(contact|phone|number)", re.IGNORECASE),
]


def detect_injection(message: str) -> tuple[bool, list[str]]:
    """
    Returns (is_injection, [matched_pattern_descriptions]).
    Does NOT modify the message — detection only.
    """
    matched = []
    for pattern in INJECTION_PATTERNS + PII_EXFIL_PATTERNS:
        if pattern.search(message):
            matched.append(pattern.pattern)
    return bool(matched), matched


def sanitize_for_parser(message: str) -> str:
    """
    Light sanitization before sending to LLM parser.
    Removes HTML tags and control characters but preserves meaning.
    Does NOT strip injection text — the parser prompt handles that.
    Injection text stripped from message would let attacker know detection occurred.
    """

    message = re.sub(r"<[^>]+>", " ", message)
    message = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", message)
    message = re.sub(r"\n{3,}", "\n\n", message)
    message = re.sub(r" {3,}", " ", message)
    return message.strip()


def log_security_event(lead_id: str, message: str, patterns_matched: list[str]) -> None:
    """Append security event to log file and stderr."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / "security_events.jsonl"

    import json
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "lead_id": lead_id,
        "patterns_matched": patterns_matched,
        "message_excerpt": message[:200],
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(event) + "\n")

    logger.warning(
        f"[SECURITY] Injection attempt detected in {lead_id}. "
        f"Patterns: {patterns_matched[:2]}... Lead will still be processed."
    )