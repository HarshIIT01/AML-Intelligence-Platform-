"""
agent.py — Dynamic LangChain Agent Orchestrator for AML Analysis.

This module wraps the graph_engine analysis functions as LangChain Tools
and creates a dynamic agent that:
  1. Parses natural language queries from compliance officers
  2. Extracts intent, entities, and filters
  3. Selectively invokes ONLY the tools needed to answer the query
  4. Returns structured, explainable results
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import pandas as pd

# ---------------------------------------------------------------------------
# Base Tool Wrapper (Ensures 'Tool' is ALWAYS defined in scope)
# ---------------------------------------------------------------------------
class SimpleTool:
    """Fallback tool wrapper when LangChain is not installed or using local rule engine."""
    def __init__(self, name: str, func: Any, description: str):
        self.name = name
        self.func = func
        self.description = description

    def invoke(self, input_value: Any = "") -> str:
        if isinstance(input_value, dict):
            return self.func(json.dumps(input_value))
        return self.func(str(input_value) if input_value is not None else "")


# ---------------------------------------------------------------------------
# Robust LangChain & Tool Imports
# ---------------------------------------------------------------------------
LLM_AVAILABLE = False

try:
    from langchain.agents import AgentExecutor, create_openai_tools_agent
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_openai import ChatOpenAI
    LLM_AVAILABLE = True
except Exception:  # pragma: no cover
    AgentExecutor = None
    create_openai_tools_agent = None
    ChatPromptTemplate = None
    MessagesPlaceholder = None
    ChatOpenAI = None
    LLM_AVAILABLE = False

# Safe Tool Import Strategy: Try modern langchain_core StructuredTool first
Tool = None
try:
    from langchain_core.tools import StructuredTool
    # Helper constructor function to match standard Tool interface
    def create_langchain_tool(name: str, func: Any, description: str):
        return StructuredTool.from_function(func=func, name=name, description=description)
    Tool = create_langchain_tool
except Exception:
    try:
        from langchain.tools import Tool as _LangchainTool
        Tool = _LangchainTool
    except Exception:
        # Fallback to SimpleTool so Tool is NEVER None
        Tool = SimpleTool


from src.graph_engine import (
    detect_cycles_tool,
    detect_smurfing_tool,
    detect_threshold_rule_tool,
    detect_typology_tool,
    eda_tool,
    geo_risk_tool,
    load_aml_data,
    single_entity_lookup,
)
from src.ml_engine import anomaly_detection_tool, feature_engineering_tool
from src.utils import DATASET_FORMAT_SAML, get_logger

logger = get_logger(__name__)


class SimpleAction:
    def __init__(self, tool_name: str, tool_input: Any):
        self.tool = tool_name
        self.tool_input = tool_input


class SimpleExecutor:
    """Adaptive Dynamic Intent Parser and Execution Planner for AML Agent."""

    def __init__(self, tools: List[Any], df: Optional[pd.DataFrame] = None, G: Optional[nx.DiGraph] = None):
        self.tools = tools
        self.df = df
        self.G = G

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        query = str(inputs.get("input", ""))
        lowered = query.lower()

        selected_tool_names: List[str] = []
        tool_inputs: List[Tuple[str, Any]] = []
        parsed_filters: Dict[str, Any] = {}
        target_pattern = "General AML Risk Analysis"
        execution_rationale = []

        # ── 1. Parse Date Filters ──────────────────────────────────────────────
        days_match = re.search(r"last\s*(\d+)\s*days?", lowered)
        if days_match:
            days = int(days_match.group(1))
            parsed_filters["time_filter_days"] = days
            execution_rationale.append(f"Extracted time filter: Last {days} days.")

        # ── 2. Parse Amount Threshold Filters ──────────────────────────────────
        amount_match = re.search(r"under\s*\$?([\d,]+)", lowered)
        if amount_match:
            cap = float(amount_match.group(1).replace(",", ""))
            parsed_filters["amount_cap"] = cap
            execution_rationale.append(f"Extracted transaction amount cap: < ${cap:,.2f}.")

        # ── 3. Parse Count Threshold Filters ───────────────────────────────────
        count_match = re.search(r"(\d+)\+\s*transactions?", lowered)
        if count_match:
            min_txns = int(count_match.group(1))
            parsed_filters["min_transaction_count"] = min_txns
            execution_rationale.append(f"Extracted minimum transaction threshold: >= {min_txns} transactions.")

        # ── 4. Parse Entity ID ─────────────────────────────────────────────────
        # Require explicit 'id' or punctuation/digits (e.g., 'customer ID 4521', 'account: 1005')
        entity_match = re.search(r"\b(?:customer|account|entity)\s+(?:id\s+)?([A-Za-z0-9_-]+)\b", query, re.I)
        entity_id = None
        if entity_match:
            candidate = entity_match.group(1).strip()
            # Ignore common non-ID words
            if candidate.lower() not in ["made", "has", "is", "was", "with", "in", "for", "the", "a", "an", "suspicious"]:
                entity_id = candidate
                parsed_filters["entity_id"] = entity_id
                execution_rationale.append(f"Targeted single-entity lookup for Customer/Account ID '{entity_id}'.")

        # ── 5. Intent Routing Logic ───────────────────────────────────────────

        # Scenario A: Single Entity Lookup ("Is customer ID 4521 suspicious?")
        if entity_id or any(k in lowered for k in ["customer id", "account id", "entity lookup", "is customer"]):
            target_pattern = "Single Entity Profile & Risk Inspection"
            selected_tool_names.append("Single_Entity_Lookup")
            tool_inputs.append(("Single_Entity_Lookup", entity_id or query))
            execution_rationale.append("Routing directly to Single_Entity_Lookup tool. Skipping full EDA and ML pipeline.")

        # Scenario B: Direct Threshold Rule ("Which customers made 10+ transactions under $10,000?")
        elif "min_transaction_count" in parsed_filters and "amount_cap" in parsed_filters:
            target_pattern = "Structuring Threshold Rule Aggregation"
            selected_tool_names.append("Threshold_Rule_Detector")
            tool_inputs.append(("Threshold_Rule_Detector", {
                "min_count": parsed_filters["min_transaction_count"],
                "amount_cap": parsed_filters["amount_cap"]
            }))
            execution_rationale.append("Executing direct Threshold_Rule_Detector. ML Anomaly Detection skipped per query specification.")

        # Scenario C: Structuring / Smurfing ("Find structuring patterns in the last 30 days")
        elif any(k in lowered for k in ["structur", "smurf", "fan-in", "fan in"]):
            target_pattern = "Structuring & Fan-In Pattern Detection"
            selected_tool_names.extend(["Feature_Engineering_Tool", "Smurfing_Detector", "Anomaly_Detection_Tool"])
            tool_inputs.append(("Feature_Engineering_Tool", parsed_filters))
            tool_inputs.append(("Smurfing_Detector", {"min_fan_in": 5, "amount_cap": parsed_filters.get("amount_cap", 10000.0)}))
            tool_inputs.append(("Anomaly_Detection_Tool", {"risk_threshold": 60.0}))
            execution_rationale.append("Selective invocation of Feature_Engineering, Smurfing_Detector, and Anomaly_Detection tools. Skipping full EDA.")

        # Scenario D: Circular Layering / Money Loops ("Find cycle patterns")
        elif any(k in lowered for k in ["cycle", "loop", "layer", "circular", "round-tripping"]):
            target_pattern = "Circular Money Loops (Layering)"
            selected_tool_names.append("Cycle_Detector")
            tool_inputs.append(("Cycle_Detector", {"min_length": 3, "max_length": 5}))
            execution_rationale.append("Invoking Cycle_Detector to search directed transaction graph loops.")

        # Scenario E: Geo Risk ("Cross border risk")
        elif any(k in lowered for k in ["geo", "geographic", "country", "cross-border", "cross border", "corridor"]):
            target_pattern = "Cross-Border & Geographic Jurisdiction Risk"
            selected_tool_names.append("Geo_Risk_Analyzer")
            tool_inputs.append(("Geo_Risk_Analyzer", ""))
            execution_rationale.append("Invoking Geo_Risk_Analyzer for corridor risk exposure.")

        # Scenario F: Full Hybrid Suspicious Activity Detection ("Analyse this dataset for suspicious activity")
        else:
            target_pattern = "Full Hybrid Suspicious Activity & ML Anomaly Detection"
            selected_tool_names.extend(["Automated_EDA", "Feature_Engineering_Tool", "Anomaly_Detection_Tool", "Smurfing_Detector", "Cycle_Detector"])
            tool_inputs.append(("Automated_EDA", ""))
            tool_inputs.append(("Feature_Engineering_Tool", parsed_filters))
            tool_inputs.append(("Anomaly_Detection_Tool", {"risk_threshold": 60.0}))
            tool_inputs.append(("Smurfing_Detector", {"min_fan_in": 5, "amount_cap": 10000.0}))
            tool_inputs.append(("Cycle_Detector", {"min_length": 3, "max_length": 5}))
            execution_rationale.append("Broad exploration query detected. Orchestrating complete tool suite: EDA -> Feature Engineering -> ML Anomaly Detection -> Topology Detectors.")

        # ── 6. Tool Execution Loop ─────────────────────────────────────────────
        intermediate_steps = []
        tool_outputs = []
        output_summary_lines = [
            f"### Query-Aware Agent Execution Summary",
            f"**User Request:** \"{query}\"",
            f"**Target Pattern:** {target_pattern}",
            f"**Extracted Filters:** {json.dumps(parsed_filters) if parsed_filters else 'None'}",
            f"**Tools Invoked:** {', '.join(selected_tool_names)}",
            f"**Execution Rationale:** {' '.join(execution_rationale)}",
            "",
            "---",
            "### Execution Results:"
        ]

        for tool_name, tool_input in tool_inputs:
            tool_obj = next((t for t in self.tools if t.name == tool_name), None)
            if not tool_obj:
                continue

            try:
                if hasattr(tool_obj, "invoke"):
                    output = tool_obj.invoke(tool_input if isinstance(tool_input, str) else json.dumps(tool_input))
                elif hasattr(tool_obj, "func"):
                    output = tool_obj.func(tool_input if isinstance(tool_input, str) else json.dumps(tool_input))
                else:
                    output = str(tool_obj)
            except Exception as ex:
                output = json.dumps({"error": f"Failed to execute tool '{tool_name}': {str(ex)}"})

            intermediate_steps.append((SimpleAction(tool_name, tool_input), output))
            tool_outputs.append({"tool": tool_name, "input": tool_input, "output": output})
            output_summary_lines.append(f"- **{tool_name}**: Successfully completed.")

        return {
            "output": "\n".join(output_summary_lines),
            "intermediate_steps": intermediate_steps,
            "tools_used": selected_tool_names,
            "tool_outputs": tool_outputs,
            "parsed_filters": parsed_filters,
            "target_pattern": target_pattern,
            "execution_rationale": " ".join(execution_rationale),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ═══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are an expert Anti-Money Laundering (AML) compliance analyst agent.
Your job is to help compliance officers investigate suspicious transaction patterns
using a suite of specialized analysis tools.

IMPORTANT RULES:
1. You must DYNAMICALLY select the appropriate tool(s) based on the user's query.
   Do NOT run all tools — only invoke what is specifically needed.
2. For general statistics or overview questions → use Automated_EDA
3. For structuring/smurfing/fan-in pattern detection → use Smurfing_Detector
4. For customer threshold rules (e.g. 10+ transactions under $10,000) → use Threshold_Rule_Detector
5. For ML anomaly detection & feature engineering → use Feature_Engineering_Tool and Anomaly_Detection_Tool
6. For circular money loops or layering detection → use Cycle_Detector
7. For investigating a specific account → use Single_Entity_Lookup
8. For laundering typology breakdowns → use Typology_Analyzer
9. For cross-border flows, corridors, and geographic risk → use Geo_Risk_Analyzer
10. Always provide clear, actionable explanations with your findings, risk scores (LOW/MEDIUM/HIGH), and escalation recommendations (MONITOR / FLAG FOR REVIEW / FILE SAR REPORT).
"""


# ═══════════════════════════════════════════════════════════════════════════════
# TOOL FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def _create_tools(
    df: pd.DataFrame,
    G: nx.DiGraph,
    dataset_format: str = "ibm",
    patterns_data: Optional[Dict[str, Any]] = None,
    use_simple_tools: bool = False,
) -> list:
    """Create Tool instances wrapping graph_engine & ml_engine functions."""

    def _run_eda(_input: str = "") -> str:
        return eda_tool(df)

    def _run_smurfing(input_str: str = "") -> str:
        min_fan_in = 5
        amount_cap = 10000.0
        try:
            if input_str and isinstance(input_str, str):
                params = json.loads(input_str)
                min_fan_in = params.get("min_fan_in", 5)
                amount_cap = params.get("amount_cap", 10000.0)
            elif isinstance(input_str, dict):
                min_fan_in = input_str.get("min_fan_in", 5)
                amount_cap = input_str.get("amount_cap", 10000.0)
        except (json.JSONDecodeError, AttributeError):
            pass
        return detect_smurfing_tool(G, min_fan_in=min_fan_in, amount_cap=amount_cap)

    def _run_threshold_rule(input_str: str = "") -> str:
        min_count = 10
        amount_cap = 10000.0
        try:
            if input_str and isinstance(input_str, str):
                params = json.loads(input_str)
                min_count = params.get("min_count", 10)
                amount_cap = params.get("amount_cap", 10000.0)
            elif isinstance(input_str, dict):
                min_count = input_str.get("min_count", 10)
                amount_cap = input_str.get("amount_cap", 10000.0)
        except (json.JSONDecodeError, AttributeError):
            pass
        return detect_threshold_rule_tool(df, min_count=min_count, amount_cap=amount_cap)

    def _run_feature_engineering(input_str: str = "") -> str:
        query_filters = {}
        try:
            if input_str and isinstance(input_str, str):
                query_filters = json.loads(input_str)
            elif isinstance(input_str, dict):
                query_filters = input_str
        except (json.JSONDecodeError, AttributeError):
            pass
        return feature_engineering_tool(df, query_filters=query_filters)

    def _run_ml_anomaly(input_str: str = "") -> str:
        risk_threshold = 60.0
        try:
            if input_str and isinstance(input_str, str):
                params = json.loads(input_str)
                risk_threshold = params.get("risk_threshold", 60.0)
            elif isinstance(input_str, dict):
                risk_threshold = input_str.get("risk_threshold", 60.0)
        except (json.JSONDecodeError, AttributeError):
            pass
        return anomaly_detection_tool(df, G=G, risk_threshold=risk_threshold)

    def _run_cycles(input_str: str = "") -> str:
        min_length = 3
        max_length = 5
        try:
            if input_str and isinstance(input_str, str):
                params = json.loads(input_str)
                min_length = params.get("min_length", 3)
                max_length = params.get("max_length", 5)
            elif isinstance(input_str, dict):
                min_length = input_str.get("min_length", 3)
                max_length = input_str.get("max_length", 5)
        except (json.JSONDecodeError, AttributeError):
            pass
        return detect_cycles_tool(G, min_length=min_length, max_length=max_length)

    def _run_entity_lookup(account_id: str) -> str:
        return single_entity_lookup(G, df, str(account_id).strip())

    def _run_typology(_input: str = "") -> str:
        return detect_typology_tool(df, patterns_data=patterns_data)

    def _run_geo_risk(_input: str = "") -> str:
        return geo_risk_tool(df)

    geo_note = (
        "Cross-border corridor and country-level laundering risk. "
        if dataset_format == DATASET_FORMAT_SAML
        else "Note: current dataset has no geographic locations; tool will return unavailable. "
    )

    # Select the tool factory dynamically
    tool_factory = SimpleTool if use_simple_tools else Tool

    tools = [
        tool_factory(
            name="Automated_EDA",
            func=_run_eda,
            description="Run Exploratory Data Analysis on the full AML dataset.",
        ),
        tool_factory(
            name="Feature_Engineering_Tool",
            func=_run_feature_engineering,
            description="Creates model-ready and rule-ready AML features (velocity, amount z-score, rolling sums, cross-border).",
        ),
        tool_factory(
            name="Anomaly_Detection_Tool",
            func=_run_ml_anomaly,
            description="Executes Machine Learning Anomaly Scoring (using trained RandomForest classifier) and statistical rules.",
        ),
        tool_factory(
            name="Threshold_Rule_Detector",
            func=_run_threshold_rule,
            description="Executes direct aggregation & threshold rules (e.g., customers making 10+ transactions under $10,000).",
        ),
        tool_factory(
            name="Smurfing_Detector",
            func=_run_smurfing,
            description="Detect structuring/smurfing (fan-in) patterns in the transaction graph.",
        ),
        tool_factory(
            name="Cycle_Detector",
            func=_run_cycles,
            description="Detect circular money loops (A→B→C→A) indicating layering networks.",
        ),
        tool_factory(
            name="Single_Entity_Lookup",
            func=_run_entity_lookup,
            description="Inspect a specific account for suspicious activity indicators.",
        ),
        tool_factory(
            name="Typology_Analyzer",
            func=_run_typology,
            description="Analyse laundering typology distribution and risk levels.",
        ),
        tool_factory(
            name="Geo_Risk_Analyzer",
            func=_run_geo_risk,
            description=geo_note + "Returns cross-border vs domestic counts and country-level exposure.",
        ),
    ]

    return tools


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT CREATION
# ═══════════════════════════════════════════════════════════════════════════════

def create_aml_agent(
    df: pd.DataFrame,
    G: nx.DiGraph,
    api_key: str,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    dataset_format: str = "ibm",
    patterns_data: Optional[Dict[str, Any]] = None,
) -> Any:
    """Create a dynamic LangChain agent or fallback executor for AML analysis."""
    logger.info("Creating AML agent with model=%s …", model_name)

    # Check if we should fall back to rule-based execution
    use_fallback = not api_key or not LLM_AVAILABLE or ChatOpenAI is None or create_openai_tools_agent is None

    # Create tools according to fallback status
    tools = _create_tools(
        df, 
        G, 
        dataset_format=dataset_format, 
        patterns_data=patterns_data, 
        use_simple_tools=use_fallback
    )

    if use_fallback:
        logger.warning("No valid OpenAI configuration or LangChain tool definition available; using local rule-based executor.")
        return SimpleExecutor(tools, df=df, G=G)

    # Initialize LLM
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
    )

    # Build prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # Create agent with OpenAI tools binding
    agent = create_openai_tools_agent(llm, tools, prompt)

    # Wrap in executor with error handling
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
        return_intermediate_steps=True,
    )

    logger.info("AML agent created successfully with %d tools", len(tools))
    return executor


# ═══════════════════════════════════════════════════════════════════════════════
# QUERY EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

def run_agent_query(
    executor: Any,
    query: str,
) -> Dict[str, Any]:
    """Execute a natural language query through the AML agent."""
    if hasattr(executor, "invoke"):
        return executor.invoke({"input": query})
    raise ValueError("Invalid executor passed to run_agent_query")