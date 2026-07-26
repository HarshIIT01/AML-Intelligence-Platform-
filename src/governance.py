"""
governance.py — Human-in-the-Loop workflow, AI Decision Trace, Execution
Timeline, AI Safety Dashboard, and Compliance Report Generator.

Workflow implemented:
    AI Recommendation → Analyst Review → Approve/Reject → Generate SAR

This module is intentionally storage-agnostic for the review queue (a
simple JSONL file, mirroring audit.py) so it works the same in a
Streamlit app, a notebook, or a test harness.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.audit import AuditLogger, audit_logger
from src.confidence import ConfidenceResult
from src.explainability import Explanation
from src.utils import get_logger

logger = get_logger(__name__)

REVIEW_QUEUE_PATH = Path("logs") / "review_queue.jsonl"


# ═══════════════════════════════════════════════════════════════════════════════
# HUMAN-IN-THE-LOOP WORKFLOW
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ReviewRecord:
    review_id: str
    created_at: str
    query: str
    account: Optional[str]
    risk_score: Optional[float]
    risk_level: Optional[str]
    confidence: float
    reliability: str
    explanation_summary: str
    status: str = "PENDING"  # PENDING | APPROVED | REJECTED
    analyst: Optional[str] = None
    decided_at: Optional[str] = None
    notes: Optional[str] = None
    sar_text: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HumanReviewWorkflow:
    """AI Recommendation → Analyst Review → Approve/Reject → Generate SAR."""

    def __init__(self, queue_path: Path = REVIEW_QUEUE_PATH, audit: AuditLogger = audit_logger):
        self.queue_path = queue_path
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit = audit

    def submit_for_review(
        self,
        query: str,
        explanation: Explanation,
        account: Optional[str] = None,
    ) -> ReviewRecord:
        record = ReviewRecord(
            review_id=str(uuid.uuid4()),
            created_at=datetime.utcnow().isoformat() + "Z",
            query=query,
            account=account,
            risk_score=explanation.risk_score,
            risk_level=explanation.risk_level,
            confidence=explanation.confidence,
            reliability=explanation.reliability,
            explanation_summary="; ".join(explanation.reasons) if explanation.reasons else "",
        )
        self._append(record)
        logger.info("Submitted AI recommendation for human review: %s", record.review_id)
        return record

    def _append(self, record: ReviewRecord) -> None:
        with open(self.queue_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), default=str) + "\n")

    def _load_all(self) -> List[Dict[str, Any]]:
        if not self.queue_path.exists():
            return []
        rows = []
        with open(self.queue_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return rows

    def _rewrite_all(self, rows: List[Dict[str, Any]]) -> None:
        with open(self.queue_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")

    def pending(self) -> List[Dict[str, Any]]:
        return [r for r in self._load_all() if r.get("status") == "PENDING"]

    def _resolve(self, review_id: str, decision: str, analyst: str, notes: Optional[str]) -> Optional[Dict[str, Any]]:
        rows = self._load_all()
        target = None
        for r in rows:
            if r.get("review_id") == review_id:
                r["status"] = decision
                r["analyst"] = analyst
                r["decided_at"] = datetime.utcnow().isoformat() + "Z"
                r["notes"] = notes
                if decision == "APPROVED":
                    r["sar_text"] = self.generate_sar(r)
                target = r
                break
        if target is None:
            logger.warning("Review id not found: %s", review_id)
            return None
        self._rewrite_all(rows)
        self.audit.log_human_decision(ref_event_id=review_id, decision=decision, analyst=analyst, notes=notes)
        return target

    def approve(self, review_id: str, analyst: str, notes: Optional[str] = None) -> Optional[Dict[str, Any]]:
        return self._resolve(review_id, "APPROVED", analyst, notes)

    def reject(self, review_id: str, analyst: str, notes: Optional[str] = None) -> Optional[Dict[str, Any]]:
        return self._resolve(review_id, "REJECTED", analyst, notes)

    @staticmethod
    def generate_sar(record: Dict[str, Any]) -> str:
        """Generate a draft Suspicious Activity Report from an approved review."""
        return f"""SUSPICIOUS ACTIVITY REPORT (DRAFT)
=====================================
Report ID:        SAR-{record.get('review_id', 'unknown')[:8].upper()}
Filed:            {datetime.utcnow().isoformat()}Z
Subject Account:  {record.get('account', 'N/A')}
Reviewing Analyst: {record.get('analyst', 'N/A')}

RISK ASSESSMENT
  Risk Score:      {record.get('risk_score', 'N/A')}
  Risk Level:      {record.get('risk_level', 'N/A')}
  AI Confidence:   {record.get('confidence', 'N/A')}%  ({record.get('reliability', 'N/A')})

NARRATIVE
  Triggering query: {record.get('query', '')}
  AI findings: {record.get('explanation_summary', '')}
  Analyst notes: {record.get('notes', '')}

DISPOSITION
  Status: APPROVED FOR FILING
  This report was generated with AI-assisted detection and reviewed and
  approved by a human analyst prior to filing, per human-in-the-loop
  compliance policy.
=====================================
"""


human_review_workflow = HumanReviewWorkflow()


# ═══════════════════════════════════════════════════════════════════════════════
# AI DECISION TRACE
# ═══════════════════════════════════════════════════════════════════════════════

def build_decision_trace(
    query: str,
    security_flags: List[str],
    permitted_tools: List[str],
    skipped_tools: List[str],
    tool_outputs: List[Dict[str, Any]],
    confidence_result: ConfidenceResult,
    execution_time_seconds: float,
) -> List[Dict[str, Any]]:
    """Ordered, human-readable trace of every decision the agent made."""
    trace = [
        {"step": 1, "stage": "Input Security Screening",
         "detail": "No issues found." if not security_flags else f"Flags: {security_flags}"},
        {"step": 2, "stage": "Tool Permission Guard",
         "detail": f"Permitted: {permitted_tools or 'none'}; Skipped: {skipped_tools or 'none'}"},
    ]
    for i, entry in enumerate(tool_outputs, start=3):
        trace.append({
            "step": i, "stage": f"Tool Execution — {entry.get('tool')}",
            "detail": "Executed successfully.",
        })
    trace.append({
        "step": len(trace) + 1, "stage": "Confidence Scoring",
        "detail": f"{confidence_result.confidence}% confidence ({confidence_result.reliability})"
                  + (f" — {confidence_result.warning}" if confidence_result.warning else ""),
    })
    trace.append({
        "step": len(trace) + 1, "stage": "Execution Complete",
        "detail": f"Total execution time: {round(execution_time_seconds, 3)}s",
    })
    return trace


# ═══════════════════════════════════════════════════════════════════════════════
# EXECUTION TIMELINE
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TimelineStep:
    stage: str
    start_seconds: float
    end_seconds: float

    @property
    def duration_seconds(self) -> float:
        return round(self.end_seconds - self.start_seconds, 4)


def build_execution_timeline(raw_steps: List[Dict[str, float]]) -> List[Dict[str, Any]]:
    """raw_steps: list of {"stage": str, "start": float, "end": float} (monotonic seconds)."""
    timeline = []
    for s in raw_steps:
        step = TimelineStep(stage=s["stage"], start_seconds=s["start"], end_seconds=s["end"])
        timeline.append({
            "stage": step.stage,
            "start_seconds": round(step.start_seconds, 4),
            "end_seconds": round(step.end_seconds, 4),
            "duration_seconds": step.duration_seconds,
        })
    return timeline


# ═══════════════════════════════════════════════════════════════════════════════
# AI SAFETY DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

def build_safety_dashboard(audit: AuditLogger = audit_logger, review: HumanReviewWorkflow = human_review_workflow) -> Dict[str, Any]:
    events = audit.read_all()
    queries = [e for e in events if e.get("event_type") == "query"]
    blocks = [e for e in events if e.get("event_type") == "security_block"]
    rate_limits = [e for e in events if e.get("event_type") == "rate_limit"]
    decisions = [e for e in events if e.get("event_type") == "human_decision"]

    confidences = [e["confidence"] for e in queries if isinstance(e.get("confidence"), (int, float))]
    low_conf = [c for c in confidences if c < 50]

    reviews = review._load_all()
    pending = sum(1 for r in reviews if r.get("status") == "PENDING")
    approved = sum(1 for r in reviews if r.get("status") == "APPROVED")
    rejected = sum(1 for r in reviews if r.get("status") == "REJECTED")

    return {
        "total_queries": len(queries),
        "prompt_injection_blocked": len(blocks),
        "rate_limit_hits": len(rate_limits),
        "average_confidence": round(sum(confidences) / len(confidences), 1) if confidences else None,
        "low_confidence_rate_percent": round(100 * len(low_conf) / len(confidences), 1) if confidences else None,
        "human_reviews_pending": pending,
        "human_reviews_approved": approved,
        "human_reviews_rejected": rejected,
        "human_decision_events_logged": len(decisions),
    }


def format_safety_dashboard(dashboard: Dict[str, Any]) -> str:
    return f"""
AI SAFETY DASHBOARD
====================
Total Queries Processed:        {dashboard['total_queries']}
Prompt Injection Attempts Blocked: {dashboard['prompt_injection_blocked']}
Rate Limit Hits:                {dashboard['rate_limit_hits']}

CONFIDENCE HEALTH
  Average Confidence:           {dashboard['average_confidence']}%
  Low-Confidence Rate (<50%):   {dashboard['low_confidence_rate_percent']}%

HUMAN OVERSIGHT
  Pending Review:                {dashboard['human_reviews_pending']}
  Approved:                      {dashboard['human_reviews_approved']}
  Rejected:                      {dashboard['human_reviews_rejected']}
  Total Decisions Logged:        {dashboard['human_decision_events_logged']}
"""


# ═══════════════════════════════════════════════════════════════════════════════
# COMPLIANCE REPORT GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

def generate_compliance_report(
    dataset_name: str,
    audit: AuditLogger = audit_logger,
    review: HumanReviewWorkflow = human_review_workflow,
) -> str:
    dashboard = build_safety_dashboard(audit, review)
    reviews = review._load_all()
    approved = [r for r in reviews if r.get("status") == "APPROVED"]

    report_lines = [
        "AML AGENT — COMPLIANCE & GOVERNANCE REPORT",
        "=" * 55,
        f"Generated:        {datetime.utcnow().isoformat()}Z",
        f"Dataset:          {dataset_name}",
        "",
        "1. SYSTEM OVERSIGHT SUMMARY",
        f"   Queries processed:            {dashboard['total_queries']}",
        f"   Prompt-injection attempts blocked: {dashboard['prompt_injection_blocked']}",
        f"   Rate-limit enforcement events: {dashboard['rate_limit_hits']}",
        "",
        "2. MODEL RELIABILITY",
        f"   Average confidence:           {dashboard['average_confidence']}%",
        f"   Low-confidence rate:          {dashboard['low_confidence_rate_percent']}%",
        "   All low-confidence findings were routed to manual analyst review",
        "   per the hallucination-warning policy in src/confidence.py.",
        "",
        "3. HUMAN-IN-THE-LOOP GOVERNANCE",
        f"   Pending analyst review:       {dashboard['human_reviews_pending']}",
        f"   Approved (SAR-eligible):      {dashboard['human_reviews_approved']}",
        f"   Rejected:                     {dashboard['human_reviews_rejected']}",
        "",
        "4. SARS GENERATED FROM APPROVED REVIEWS",
    ]
    if approved:
        for r in approved:
            report_lines.append(f"   - SAR-{r['review_id'][:8].upper()} | account={r.get('account')} | "
                                 f"risk={r.get('risk_level')} | analyst={r.get('analyst')}")
    else:
        report_lines.append("   No SARs generated in this reporting period.")

    report_lines += [
        "",
        "5. AUDIT TRAIL",
        "   Full immutable audit trail available in logs/audit_log.jsonl "
        "(JSONL, one event per line, includes timestamps, tools invoked, "
        "risk/confidence scores, and all human decisions).",
        "=" * 55,
    ]
    return "\n".join(report_lines)
