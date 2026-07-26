"""
audit.py — Audit Log.

Append-only JSONL audit trail of every query the agent processes, plus
follow-up analyst decisions from the human-in-the-loop workflow. JSONL
is used (one JSON object per line) so the log can be tailed, streamed,
and grepped without loading the whole file, and is trivially resumable
after a crash.

Fields logged per query event:
  timestamp, event_id, session_id, query, intent, tools_used,
  risk_score, confidence, reliability, execution_time_seconds,
  security_flags, analyst_decision (filled in later by a human-review event)
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils import get_logger

logger = get_logger(__name__)

DEFAULT_LOG_DIR = Path("logs")
DEFAULT_LOG_FILE = "audit_log.jsonl"


@dataclass
class AuditEvent:
    event_id: str
    event_type: str  # "query" | "human_decision" | "security_block" | "rate_limit"
    timestamp: str
    session_id: Optional[str] = None
    query: Optional[str] = None
    intent: Optional[List[str]] = None
    tools_used: Optional[List[str]] = None
    risk_score: Optional[float] = None
    confidence: Optional[float] = None
    reliability: Optional[str] = None
    execution_time_seconds: Optional[float] = None
    security_flags: Optional[List[str]] = None
    analyst_decision: Optional[str] = None
    analyst: Optional[str] = None
    notes: Optional[str] = None
    ref_event_id: Optional[str] = None  # links a human_decision event back to its query event

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items()}


class AuditLogger:
    """Append-only JSONL audit trail."""

    def __init__(self, log_dir: str = str(DEFAULT_LOG_DIR), filename: str = DEFAULT_LOG_FILE):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / filename

    def _write(self, event: AuditEvent) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event.to_dict(), default=str) + "\n")
        logger.info("Audit event logged: %s (%s)", event.event_type, event.event_id)

    def log_query(
        self,
        query: str,
        intent: Optional[List[str]] = None,
        tools_used: Optional[List[str]] = None,
        risk_score: Optional[float] = None,
        confidence: Optional[float] = None,
        reliability: Optional[str] = None,
        execution_time_seconds: Optional[float] = None,
        session_id: Optional[str] = None,
        security_flags: Optional[List[str]] = None,
        analyst_decision: Optional[str] = None,
    ) -> str:
        event = AuditEvent(
            event_id=str(uuid.uuid4()),
            event_type="query",
            timestamp=datetime.utcnow().isoformat() + "Z",
            session_id=session_id,
            query=query,
            intent=intent,
            tools_used=tools_used,
            risk_score=risk_score,
            confidence=confidence,
            reliability=reliability,
            execution_time_seconds=execution_time_seconds,
            security_flags=security_flags,
            analyst_decision=analyst_decision,
        )
        self._write(event)
        return event.event_id

    def log_security_block(self, query: str, reason: str, session_id: Optional[str] = None) -> str:
        event = AuditEvent(
            event_id=str(uuid.uuid4()),
            event_type="security_block",
            timestamp=datetime.utcnow().isoformat() + "Z",
            session_id=session_id,
            query=query,
            security_flags=[reason],
        )
        self._write(event)
        return event.event_id

    def log_rate_limit(self, session_id: str, retry_after: float) -> str:
        event = AuditEvent(
            event_id=str(uuid.uuid4()),
            event_type="rate_limit",
            timestamp=datetime.utcnow().isoformat() + "Z",
            session_id=session_id,
            notes=f"retry_after={retry_after}s",
        )
        self._write(event)
        return event.event_id

    def log_human_decision(
        self,
        ref_event_id: str,
        decision: str,  # "APPROVED" | "REJECTED"
        analyst: str,
        notes: Optional[str] = None,
    ) -> str:
        event = AuditEvent(
            event_id=str(uuid.uuid4()),
            event_type="human_decision",
            timestamp=datetime.utcnow().isoformat() + "Z",
            analyst_decision=decision,
            analyst=analyst,
            notes=notes,
            ref_event_id=ref_event_id,
        )
        self._write(event)
        return event.event_id

    def read_all(self) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        events = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return events

    def read_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self.read_all()[-limit:]


audit_logger = AuditLogger()
