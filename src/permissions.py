"""
permissions.py — Tool Permission Guard.

Maps a query's inferred INTENT to the set of tools that are actually
allowed to run for it. Even if the LLM (or SimpleExecutor) decides to
call a tool, this guard is the final gate: any tool call outside the
allowed set for the detected intent(s) is rejected and logged rather
than silently executed.

This protects against:
  - An LLM hallucinating an irrelevant/expensive tool call
  - A prompt-injected instruction trying to force a specific tool
  - Wasted execution time on tools that can't answer the query anyway
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from src.utils import get_logger

logger = get_logger(__name__)


# Canonical tool names as defined in agent.py::_create_tools
ALL_TOOLS: Set[str] = {
    "Automated_EDA",
    "Smurfing_Detector",
    "Cycle_Detector",
    "Single_Entity_Lookup",
    "Typology_Analyzer",
    "Geo_Risk_Analyzer",
}

# intent -> keyword triggers -> allowed tool(s)
# Mirrors the routing keywords already used in agent.SimpleExecutor so the
# guard and the router never disagree about what a query is "about".
INTENT_KEYWORDS: Dict[str, List[str]] = {
    "overview": ["overview", "baseline", "statistics", "summary", "eda", "general stats"],
    "smurfing": ["smurf", "structur", "fan-in", "fan in", "under $10,000", "under 10000", "threshold", "small deposit"],
    "cycle": ["cycle", "loop", "layer", "circular", "round-tripping"],
    "entity": ["account", "customer", "entity", "profile"],
    "typology": ["typology", "breakdown", "category", "pattern"],
    "geo": ["geo", "geographic", "country", "cross-border", "cross border", "corridor", "jurisdiction", "international"],
}

INTENT_TOOL_MAP: Dict[str, Set[str]] = {
    "overview": {"Automated_EDA"},
    "smurfing": {"Smurfing_Detector"},
    "cycle": {"Cycle_Detector"},
    "entity": {"Single_Entity_Lookup"},
    "typology": {"Typology_Analyzer"},
    "geo": {"Geo_Risk_Analyzer"},
}


@dataclass
class PermissionCheckResult:
    query: str
    detected_intents: List[str]
    allowed_tools: Set[str]
    requested_tools: Set[str] = field(default_factory=set)
    permitted_tools: Set[str] = field(default_factory=set)
    skipped_tools: Set[str] = field(default_factory=set)


class ToolPermissionGuard:
    """Intent → allowed-tools mapping with reject + logging of skipped tools."""

    def __init__(self, intent_tool_map: Dict[str, Set[str]] = None):
        self.intent_tool_map = intent_tool_map or INTENT_TOOL_MAP

    def infer_intents(self, query: str) -> List[str]:
        lowered = query.lower()
        intents = [
            intent for intent, keywords in INTENT_KEYWORDS.items()
            if any(kw in lowered for kw in keywords)
        ]
        return intents or ["overview"]  # default fallback intent

    def allowed_tools_for_query(self, query: str) -> Set[str]:
        intents = self.infer_intents(query)
        allowed: Set[str] = set()
        for intent in intents:
            allowed |= self.intent_tool_map.get(intent, set())
        return allowed or {"Automated_EDA"}

    def check(self, query: str, requested_tools: List[str]) -> PermissionCheckResult:
        """Validate a list of tool names the agent/LLM wants to run.

        Returns a PermissionCheckResult with permitted vs skipped tools.
        Skipped tools are logged (never silently dropped without a trace).
        """
        intents = self.infer_intents(query)
        allowed = self.allowed_tools_for_query(query)
        requested_set = set(requested_tools)

        permitted = requested_set & allowed
        skipped = requested_set - allowed

        if skipped:
            logger.info(
                "Tool permission guard skipped %s for query intents=%s "
                "(not in allowed set %s)",
                sorted(skipped), intents, sorted(allowed),
            )

        return PermissionCheckResult(
            query=query,
            detected_intents=intents,
            allowed_tools=allowed,
            requested_tools=requested_set,
            permitted_tools=permitted,
            skipped_tools=skipped,
        )


permission_guard = ToolPermissionGuard()
