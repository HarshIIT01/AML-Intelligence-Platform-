"""
confidence.py — Confidence Engine & Hallucination Warning.

Combines multiple independent risk signals (rule-based score, graph
structure score, typology-label score, an optional ML score, and
cross-tool agreement) into a single 0-100 confidence figure with a
human-readable reliability level, and raises a manual-review warning
whenever confidence is too low to trust unattended.

The design goal: an LLM narrative can be fluent and still be wrong. This
module never trusts the LLM's own self-reported confidence — it derives
confidence purely from the deterministic tool outputs (risk_score fields,
number of corroborating tools, presence of confirmed typology labels).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.utils import get_logger

logger = get_logger(__name__)

# Weights for each available evidence component. Missing components are
# dropped and the remaining weights are renormalised to sum to 1.0.
COMPONENT_WEIGHTS: Dict[str, float] = {
    "rule_score": 0.35,
    "graph_score": 0.30,
    "typology_score": 0.20,
    "ml_score": 0.10,
    "tool_agreement": 0.05,
}

RELIABILITY_THRESHOLDS = [
    (85, "VERY HIGH"),
    (70, "HIGH"),
    (50, "MODERATE"),
    (30, "LOW"),
    (0, "VERY LOW"),
]

LOW_CONFIDENCE_THRESHOLD = 50  # below this, force a manual-review warning


@dataclass
class ConfidenceResult:
    confidence: float
    reliability: str
    components_used: Dict[str, float] = field(default_factory=dict)
    requires_manual_review: bool = False
    warning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "confidence": self.confidence,
            "reliability": self.reliability,
            "components_used": self.components_used,
            "requires_manual_review": self.requires_manual_review,
            "warning": self.warning,
        }


def _reliability_level(score: float) -> str:
    for threshold, label in RELIABILITY_THRESHOLDS:
        if score >= threshold:
            return label
    return "VERY LOW"


class ConfidenceEngine:
    """Computes a defensible 0-100 confidence score from available evidence."""

    def compute(
        self,
        rule_score: Optional[float] = None,
        graph_score: Optional[float] = None,
        typology_score: Optional[float] = None,
        ml_score: Optional[float] = None,
        tool_agreement: Optional[float] = None,
    ) -> ConfidenceResult:
        """All inputs are 0-100 (or None if unavailable for this query)."""
        available: Dict[str, float] = {}
        for name, value in [
            ("rule_score", rule_score),
            ("graph_score", graph_score),
            ("typology_score", typology_score),
            ("ml_score", ml_score),
            ("tool_agreement", tool_agreement),
        ]:
            if value is not None:
                available[name] = max(0.0, min(100.0, float(value)))

        if not available:
            return ConfidenceResult(
                confidence=0.0,
                reliability="VERY LOW",
                components_used={},
                requires_manual_review=True,
                warning=(
                    "No scoring evidence was available for this result. "
                    "Treat this output as UNVERIFIED and route to manual analyst review."
                ),
            )

        weight_sum = sum(COMPONENT_WEIGHTS[name] for name in available)
        weighted_score = sum(
            available[name] * (COMPONENT_WEIGHTS[name] / weight_sum) for name in available
        )
        weighted_score = round(weighted_score, 1)

        reliability = _reliability_level(weighted_score)
        requires_review = weighted_score < LOW_CONFIDENCE_THRESHOLD or len(available) == 1
        warning = None
        if requires_review:
            reasons = []
            if weighted_score < LOW_CONFIDENCE_THRESHOLD:
                reasons.append(f"combined confidence ({weighted_score}%) is below the {LOW_CONFIDENCE_THRESHOLD}% threshold")
            if len(available) == 1:
                reasons.append("only a single scoring signal was available (no cross-validation)")
            warning = (
                "⚠️ HALLUCINATION / LOW-RELIABILITY WARNING: "
                + "; ".join(reasons)
                + ". This result should be manually reviewed by an analyst before "
                  "any action (e.g. SAR filing) is taken."
            )
            logger.warning("Low confidence result flagged for manual review: %s", warning)

        return ConfidenceResult(
            confidence=weighted_score,
            reliability=reliability,
            components_used=available,
            requires_manual_review=requires_review,
            warning=warning,
        )

    # ── Convenience: derive scores directly from tool JSON outputs ────────
    def compute_from_tool_outputs(self, tool_outputs: List[Dict[str, Any]]) -> ConfidenceResult:
        """tool_outputs: list of {"tool": str, "input": Any, "output": str(JSON)}.

        Extracts rule_score (average flagged risk_score), graph_score
        (present when Cycle_Detector/Smurfing_Detector ran, since those
        are graph-structural tools), typology_score (bonus when confirmed
        typology labels are present), and tool_agreement (fraction of
        tools that independently flagged elevated risk).
        """
        rule_scores: List[float] = []
        graph_scores: List[float] = []
        typology_hits = 0
        tools_run = 0
        tools_flagging_risk = 0

        GRAPH_TOOLS = {"Cycle_Detector", "Smurfing_Detector"}

        for entry in tool_outputs:
            tool_name = entry.get("tool")
            raw_output = entry.get("output")
            tools_run += 1

            parsed: Optional[Dict[str, Any]] = None
            if isinstance(raw_output, str):
                try:
                    parsed = json.loads(raw_output)
                except (json.JSONDecodeError, TypeError):
                    parsed = None
            elif isinstance(raw_output, dict):
                parsed = raw_output

            if not parsed:
                continue

            flagged = parsed.get("flagged_accounts") or parsed.get("flagged_cycles") or []
            if flagged:
                scores = [f.get("risk_score", 0) for f in flagged if isinstance(f, dict)]
                if scores:
                    avg = sum(scores) / len(scores)
                    rule_scores.append(avg)
                    tools_flagging_risk += 1
                    if tool_name in GRAPH_TOOLS:
                        graph_scores.append(avg)
                    for f in flagged:
                        if isinstance(f, dict) and f.get("confirmed_typologies"):
                            typology_hits += 1

        rule_score = sum(rule_scores) / len(rule_scores) if rule_scores else None
        graph_score = sum(graph_scores) / len(graph_scores) if graph_scores else None
        typology_score = min(100.0, 40.0 + typology_hits * 15) if typology_hits else None
        tool_agreement = (
            round(100.0 * tools_flagging_risk / tools_run, 1) if tools_run else None
        )

        return self.compute(
            rule_score=rule_score,
            graph_score=graph_score,
            typology_score=typology_score,
            ml_score=None,  # no ML model wired in yet — extend here if one is added
            tool_agreement=tool_agreement,
        )


confidence_engine = ConfidenceEngine()


def hallucination_banner(result: ConfidenceResult) -> str:
    """Render the confidence/reliability/warning block shown to analysts."""
    lines = [
        f"Confidence: {result.confidence}%  |  Reliability: {result.reliability}",
    ]
    if result.requires_manual_review:
        lines.append(result.warning or "⚠️ Manual review recommended.")
    return "\n".join(lines)
