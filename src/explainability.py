"""
explainability.py — Explainability Layer.

Turns raw tool-output JSON (from graph_engine.py) plus a ConfidenceResult
(from confidence.py) into a structured Explanation that surfaces:
  - risk score & level
  - confidence & reliability
  - plain-language reasons
  - triggered rules
  - graph evidence (edges/paths that drove the finding)
  - recommendation (analyst action)

This is what feeds the "AI Decision Trace" and the analyst-facing report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.confidence import ConfidenceResult
from src.utils import classify_risk, get_logger

logger = get_logger(__name__)


@dataclass
class Explanation:
    tool: str
    risk_score: Optional[float]
    risk_level: Optional[str]
    confidence: float
    reliability: str
    reasons: List[str] = field(default_factory=list)
    triggered_rules: List[str] = field(default_factory=list)
    graph_evidence: List[Dict[str, Any]] = field(default_factory=list)
    recommendation: str = "No action required."
    warning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool,
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "confidence": self.confidence,
            "reliability": self.reliability,
            "reasons": self.reasons,
            "triggered_rules": self.triggered_rules,
            "graph_evidence": self.graph_evidence,
            "recommendation": self.recommendation,
            "warning": self.warning,
        }

    def to_markdown(self) -> str:
        lines = [
            f"### Explanation — {self.tool}",
            f"- **Risk score:** {self.risk_score if self.risk_score is not None else 'n/a'}"
            f"{f' ({self.risk_level})' if self.risk_level else ''}",
            f"- **Confidence:** {self.confidence}% ({self.reliability})",
        ]
        if self.reasons:
            lines.append("- **Reasons:**")
            lines += [f"  - {r}" for r in self.reasons]
        if self.triggered_rules:
            lines.append("- **Triggered rules:**")
            lines += [f"  - {r}" for r in self.triggered_rules]
        if self.graph_evidence:
            lines.append(f"- **Graph evidence:** {len(self.graph_evidence)} supporting edge(s)/path(s) available.")
        lines.append(f"- **Recommendation:** {self.recommendation}")
        if self.warning:
            lines.append(f"- {self.warning}")
        return "\n".join(lines)


class ExplainabilityEngine:
    """Builds Explanation objects from graph_engine tool output JSON."""

    def explain_tool_output(
        self,
        tool_name: str,
        raw_output: Any,
        confidence_result: ConfidenceResult,
    ) -> Explanation:
        parsed = self._parse(raw_output)
        if parsed is None:
            return Explanation(
                tool=tool_name,
                risk_score=None,
                risk_level=None,
                confidence=confidence_result.confidence,
                reliability=confidence_result.reliability,
                reasons=["Tool output could not be parsed for explanation."],
                recommendation="Review raw tool output manually.",
                warning=confidence_result.warning,
            )

        dispatch = {
            "Smurfing_Detector": self._explain_flagged_accounts,
            "Cycle_Detector": self._explain_flagged_cycles,
            "Single_Entity_Lookup": self._explain_entity,
            "Typology_Analyzer": self._explain_typology,
            "Geo_Risk_Analyzer": self._explain_geo,
            "Automated_EDA": self._explain_eda,
        }
        handler = dispatch.get(tool_name, self._explain_generic)
        explanation = handler(tool_name, parsed)
        explanation.confidence = confidence_result.confidence
        explanation.reliability = confidence_result.reliability
        explanation.warning = confidence_result.warning
        return explanation

    def build_from_query(
        self,
        tool_outputs: List[Dict[str, Any]],
        confidence_result: ConfidenceResult,
    ) -> List[Explanation]:
        return [
            self.explain_tool_output(entry.get("tool", "unknown"), entry.get("output"), confidence_result)
            for entry in tool_outputs
        ]

    # ── Parsing ──────────────────────────────────────────────────────────
    @staticmethod
    def _parse(raw_output: Any) -> Optional[Dict[str, Any]]:
        if isinstance(raw_output, dict):
            return raw_output
        if isinstance(raw_output, str):
            try:
                return json.loads(raw_output)
            except json.JSONDecodeError:
                return None
        return None

    # ── Per-tool explanation builders ──────────────────────────────────────
    def _explain_flagged_accounts(self, tool_name: str, parsed: Dict[str, Any]) -> Explanation:
        flagged = parsed.get("flagged_accounts", [])
        top = flagged[0] if flagged else None
        risk_score = top.get("risk_score") if top else None
        risk_level = top.get("risk_level") if top else None
        reasons = [f"{parsed.get('total_flagged', 0)} account(s) flagged for {parsed.get('typology', tool_name)}."]
        if top:
            reasons.append(top.get("explanation", ""))
        triggered_rules = []
        if top:
            triggered_rules.append(f"Fan-in ≥ {parsed.get('parameters', {}).get('min_fan_in', 'n/a')} distinct senders")
            triggered_rules.append(f"Per-transaction amount < {parsed.get('parameters', {}).get('amount_cap', 'n/a')}")
        evidence = parsed.get("subgraph_edges", [])[:20]
        recommendation = top.get("recommended_action") if top else "No accounts met the flagging threshold."
        return Explanation(
            tool=tool_name, risk_score=risk_score, risk_level=risk_level,
            confidence=0, reliability="", reasons=reasons,
            triggered_rules=triggered_rules, graph_evidence=evidence,
            recommendation=recommendation or "No action required.",
        )

    def _explain_flagged_cycles(self, tool_name: str, parsed: Dict[str, Any]) -> Explanation:
        flagged = parsed.get("flagged_cycles") or parsed.get("cycles") or parsed.get("flagged_accounts", [])
        top = flagged[0] if flagged else None
        risk_score = top.get("risk_score") if top else None
        risk_level = top.get("risk_level") if top else None
        reasons = [f"{len(flagged)} circular flow(s) detected."]
        if top:
            reasons.append(top.get("explanation", str(top.get("path", ""))))
        evidence = flagged[:20]
        recommendation = top.get("recommended_action") if top else "No circular flows detected."
        return Explanation(
            tool=tool_name, risk_score=risk_score, risk_level=risk_level,
            confidence=0, reliability="", reasons=reasons,
            triggered_rules=["Directed cycle length within configured min/max range"],
            graph_evidence=evidence,
            recommendation=recommendation or "No action required.",
        )

    def _explain_entity(self, tool_name: str, parsed: Dict[str, Any]) -> Explanation:
        risk_score = parsed.get("risk_score")
        risk_level = classify_risk(risk_score) if isinstance(risk_score, (int, float)) else parsed.get("risk_level")
        reasons = [parsed.get("summary", "Entity profile computed.")]
        return Explanation(
            tool=tool_name, risk_score=risk_score, risk_level=risk_level,
            confidence=0, reliability="", reasons=reasons,
            triggered_rules=parsed.get("risk_factors", []),
            graph_evidence=parsed.get("counterparties", [])[:20] if isinstance(parsed.get("counterparties"), list) else [],
            recommendation=parsed.get("recommended_action", "Review account profile."),
        )

    def _explain_typology(self, tool_name: str, parsed: Dict[str, Any]) -> Explanation:
        breakdown = parsed.get("breakdown") or parsed.get("typologies", [])
        reasons = [f"{len(breakdown)} typolog(y/ies) represented in this dataset."]
        return Explanation(
            tool=tool_name, risk_score=None, risk_level=None,
            confidence=0, reliability="", reasons=reasons,
            triggered_rules=[], graph_evidence=[],
            recommendation="Prioritise review of HIGH-risk typology categories.",
        )

    def _explain_geo(self, tool_name: str, parsed: Dict[str, Any]) -> Explanation:
        if parsed.get("has_geo_data") is False:
            return Explanation(
                tool=tool_name, risk_score=None, risk_level=None,
                confidence=0, reliability="",
                reasons=["Dataset has no geographic location columns (requires SAML-D)."],
                recommendation="Re-run with a geo-enabled dataset if cross-border risk analysis is required.",
            )
        corridors = parsed.get("top_corridors", [])
        reasons = [f"{len(corridors)} cross-border corridor(s) identified."]
        return Explanation(
            tool=tool_name, risk_score=None, risk_level=None,
            confidence=0, reliability="", reasons=reasons,
            triggered_rules=[], graph_evidence=corridors[:20],
            recommendation="Review high-exposure corridors for sanctioned/high-risk jurisdictions.",
        )

    def _explain_eda(self, tool_name: str, parsed: Dict[str, Any]) -> Explanation:
        return Explanation(
            tool=tool_name, risk_score=None, risk_level=None,
            confidence=0, reliability="",
            reasons=["Baseline exploratory statistics computed — informational only, not a risk finding."],
            recommendation="No action required; use as context for further investigation.",
        )

    def _explain_generic(self, tool_name: str, parsed: Dict[str, Any]) -> Explanation:
        return Explanation(
            tool=tool_name, risk_score=None, risk_level=None,
            confidence=0, reliability="",
            reasons=["No specific explanation template for this tool; showing raw summary."],
            recommendation="Review raw tool output manually.",
        )


explainability_engine = ExplainabilityEngine()
