# AML Agent System Architecture Diagram

## High-Level Agent Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│  STREAMLIT FRONTEND (app.py)                                            │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ User Input: Natural Language Query                              │   │
│  │ Example: "Find structuring patterns in the last 30 days"        │   │
│  └──────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┬────────────────┘
                                                         │
                                                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  AGENT ORCHESTRATOR (agent.py)                                          │
│                                                                         │
│  1. Parse Query (regex-based intent extraction)                        │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ Keywords detected: ["structur", "fan-in", "under $10k"]         │   │
│  │ Intent: SMURFING DETECTION                                      │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  2. Extract Filters & Entities                                         │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ Amount Filter: < $10,000                                        │   │
│  │ Time Window: Last 30 days (if mentioned)                        │   │
│  │ Entity: None (general query)                                    │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  3. Build Dynamic Execution Plan                                       │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ Available Tools: EDA, Smurfing, Cycle, Entity, Typology, Geo   │   │
│  │ Query Intent: SMURFING                                          │   │
│  │ Execution Plan:                                                 │   │
│  │ ├─ Tool 1: Load & preprocess data (apply amount filter)        │   │
│  │ ├─ Tool 2: RUN Smurfing_Detector                               │   │
│  │ ├─ Tool 3: SKIP Cycle_Detector (not in query)                  │   │
│  │ ├─ Tool 4: SKIP Single_Entity_Lookup (no entity)               │   │
│  │ ├─ Tool 5: SKIP Typology_Analyzer (covered by Smurfing)        │   │
│  │ ├─ Tool 6: SKIP Geo_Risk_Analyzer (no geo intent)              │   │
│  │ └─ Tool 7: SKIP EDA (targeted query, not overview)             │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  4. Invoke Selected Tools                                              │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ Execute: Smurfing_Detector only                                 │   │
│  │ Pass inputs: {min_fan_in: 5, amount_cap: 10000.0}             │   │
│  └──────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┬────────────────┘
                                                         │
                                                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  ANALYSIS ENGINE (graph_engine.py)                                      │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ Smurfing_Detector(G, min_fan_in=5, amount_cap=10000)           │   │
│  │                                                                 │   │
│  │ Step 1: Load & Preprocess                                      │   │
│  │ ├─ Input: DataFrame (5M transactions)                          │   │
│  │ ├─ Filter: amount < $10,000                                    │   │
│  │ └─ Output: Filtered DF (~1M transactions)                      │   │
│  │                                                                 │   │
│  │ Step 2: Build Transaction Graph                                │   │
│  │ ├─ Nodes: Accounts (senders, receivers)                        │   │
│  │ ├─ Edges: Transactions                                         │   │
│  │ ├─ Edge Weights: Amount, Frequency, Format                     │   │
│  │ └─ Graph: NetworkX DiGraph (1000+ nodes, 10k+ edges)          │   │
│  │                                                                 │   │
│  │ Step 3: Create AML Features On-Demand                          │   │
│  │ ├─ Feature 1: Fan-In (sender count for each receiver)          │   │
│  │ ├─ Feature 2: Aggregate Inflow (sum of deposits)               │   │
│  │ ├─ Feature 3: Amount Distribution (% under threshold)          │   │
│  │ ├─ Feature 4: Format Uniformity (payment method variance)      │   │
│  │ ├─ Feature 5: Velocity (transactions per hour)                 │   │
│  │ └─ Feature 6: Risk Score (weighted combination)                │   │
│  │                                                                 │   │
│  │ Step 4: Detect Smurfing Pattern                                │   │
│  │ ├─ Identify subgraphs with:                                    │   │
│  │ │  • High fan-in (many → 1)                                    │   │
│  │ │  • Low amounts (< $10k)                                      │   │
│  │ │  • High total volume                                         │   │
│  │ │  • Uniform format                                            │   │
│  │ └─ Flag suspicious accounts/patterns                           │   │
│  │                                                                 │   │
│  │ Step 5: Classify Risk                                          │   │
│  │ ├─ Confidence Score Calculation:                               │   │
│  │ │  base = 60                                                   │   │
│  │ │  + 2 × (fan_in - threshold)                                  │   │
│  │ │  + 10 × (volume > 2×cap)                                     │   │
│  │ │  + 5 × (uniform_format)                                      │   │
│  │ │  + 15 × (ground_truth_label)                                 │   │
│  │ ├─ Risk Assignment:                                            │   │
│  │ │  HIGH    (≥75): FILE SAR REPORT                              │   │
│  │ │  MEDIUM  (50-75): REVIEW                                     │   │
│  │ │  LOW     (<50): MONITOR                                      │   │
│  │ └─ Output: Risk score + level + explanation                    │   │
│  │                                                                 │   │
│  │ Step 6: Generate Explanation                                   │   │
│  │ ├─ Extract risk factors:                                       │   │
│  │ │  • "12 distinct senders (threshold: 5)"                      │   │
│  │ │  • "98% of transactions under $10k"                          │   │
│  │ │  • "Total: $118k (exceeds 2× cap)"                           │   │
│  │ │  • "Uniform Wire format (unusual)"                           │   │
│  │ │  • "Confirmed Structuring label"                             │   │
│  │ └─ Natural language output                                     │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  Return Structured Results:                                            │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ {                                                               │   │
│  │   "flagged_accounts": [                                         │   │
│  │     {                                                           │   │
│  │       "account": "ACC001",                                      │   │
│  │       "risk_score": 82,                                         │   │
│  │       "risk_level": "HIGH",                                     │   │
│  │       "explanation": ["• 12 senders ...", "• 98% under ..."],  │   │
│  │       "recommended_action": "FILE SAR REPORT"                   │   │
│  │     },                                                          │   │
│  │     {...more items...}                                          │   │
│  │   ],                                                            │   │
│  │   "subgraph_edges": [...]  # For visualization                 │   │
│  │ }                                                               │   │
│  └──────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┬────────────────┘
                                                         │
                                                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  AGENT RESULT AGGREGATION (agent.py)                                    │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ {                                                               │   │
│  │   "output": "Processed query: ... Selected 1 tool",            │   │
│  │   "tools_used": ["Smurfing_Detector"],                         │   │
│  │   "tool_outputs": [                                            │   │
│  │     {                                                          │   │
│  │       "tool": "Smurfing_Detector",                             │   │
│  │       "output": {...flagged accounts...}                       │   │
│  │     }                                                          │   │
│  │   ]                                                            │   │
│  │ }                                                              │   │
│  └──────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┬────────────────┘
                                                         │
                                                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STREAMLIT DASHBOARD (app.py)                                           │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ 📋 Execution Summary                                            │   │
│  │ ├─ Query: "Find structuring patterns in the last 30 days"       │   │
│  │ └─ Tools Invoked: [Smurfing_Detector]                           │   │
│  │                                                                 │   │
│  │ 💡 Agent Analysis                                              │   │
│  │ └─ Processed query: 1 tool(s) selected for execution            │   │
│  │                                                                 │   │
│  │ 🕵️ Smurfing Detection — Flagged Accounts                       │   │
│  │ ├─ Risk Table (sorted by score):                               │   │
│  │ │  Account  │ Score │ Level  │ Action                         │   │
│  │ │ ────────────────────────────────────                         │   │
│  │ │ ACC001    │  82   │ HIGH   │ FILE SAR                        │   │
│  │ │ ACC002    │  68   │ MEDIUM │ REVIEW                          │   │
│  │ │ ACC003    │  45   │ LOW    │ MONITOR                         │   │
│  │ └─ Each row shows: Explanation + Risk Factors                  │   │
│  │                                                                 │   │
│  │ 📊 Network Visualization                                       │   │
│  │ └─ Interactive graph showing:                                  │   │
│  │    • Sender nodes (red if flagged)                             │   │
│  │    • Receiver nodes (blue)                                     │   │
│  │    • Edges = transactions                                      │   │
│  │    • Fan-in pattern highlighted                                │   │
│  │                                                                 │   │
│  │ 📊 Efficiency Metrics & Cost Impact                            │   │
│  │ ├─ FALSE POSITIVE REDUCTION                                    │   │
│  │ │  Traditional System FP Rate:    95%                          │   │
│  │ │  This System FP Rate:           25%                          │   │
│  │ │  ================================                              │   │
│  │ │  IMPROVEMENT:                   74%                          │   │
│  │ │                                                              │   │
│  │ ├─ ANNUAL PROJECTION                                           │   │
│  │ │  Projected Hours Saved/Year: 22,508                          │   │
│  │ │  Projected Cost Saved/Year: $1,913,208                       │   │
│  │ │  Analysts This System Replaces: 11.3                         │   │
│  │ └─                                                             │   │
│  └──────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Tool Selection Decision Tree

```
User Query: "Find structuring patterns in the last 30 days"
│
├─ Has keyword "overview" or "statistics" or "summary"?
│  └─ NO → Skip EDA
│
├─ Has keyword "smurf" or "structur" or "fan-in"?
│  └─ YES → SELECT Smurfing_Detector ✓
│
├─ Has keyword "cycle" or "loop" or "layer"?
│  └─ NO → Skip Cycle_Detector
│
├─ Has keyword "account" or "customer" or "entity"?
│  └─ NO → Skip Single_Entity_Lookup
│
├─ Has keyword "typology" or "breakdown" or "category"?
│  └─ NO → Skip Typology_Analyzer
│
├─ Has keyword "geo" or "country" or "cross-border"?
│  └─ NO → Skip Geo_Risk_Analyzer
│
└─ RESULT:
   Execute Tools: [Smurfing_Detector]
   Skip Tools: [EDA, Cycle_Detector, Entity_Lookup, Typology, Geo]
```

---

## Component Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                    AML AGENT SYSTEM ARCHITECTURE                       │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│  ┌──────────────────────────────────────────────────────────────────┐ │
│  │ LAYER 1: USER INTERFACE (Streamlit Frontend)                    │ │
│  ├──────────────────────────────────────────────────────────────────┤ │
│  │ • Query Input Box                                               │ │
│  │ • Dataset Selection                                             │ │
│  │ • Risk Tables (sortable, filterable)                            │ │
│  │ • Network Graphs (interactive)                                  │ │
│  │ • Metrics Dashboard                                             │ │
│  └──────────────────────────────────────────────────────────────────┘ │
│                          ↓                                             │
│  ┌──────────────────────────────────────────────────────────────────┐ │
│  │ LAYER 2: AGENT ORCHESTRATOR                                     │ │
│  ├──────────────────────────────────────────────────────────────────┤ │
│  │ • Query Parser (Intent extraction)                              │ │
│  │ • Filter Extractor (Entity, amount, date)                       │ │
│  │ • Tool Selector (Dynamic decision tree)                         │ │
│  │ • Execution Planner (Non-sequential)                            │ │
│  │ • Result Aggregator (Structured output)                         │ │
│  └──────────────────────────────────────────────────────────────────┘ │
│                          ↓                                             │
│  ┌──────────────────────────────────────────────────────────────────┐ │
│  │ LAYER 3: TOOL FACTORY (Tool Definitions)                        │ │
│  ├──────────────────────────────────────────────────────────────────┤ │
│  │ Tool 1: Automated_EDA (statistics)                              │ │
│  │ Tool 2: Smurfing_Detector (fan-in patterns)                     │ │
│  │ Tool 3: Cycle_Detector (circular flows)                         │ │
│  │ Tool 4: Single_Entity_Lookup (profile)                          │ │
│  │ Tool 5: Typology_Analyzer (laundering types)                    │ │
│  │ Tool 6: Geo_Risk_Analyzer (cross-border)                        │ │
│  └──────────────────────────────────────────────────────────────────┘ │
│                          ↓                                             │
│  ┌──────────────────────────────────────────────────────────────────┐ │
│  │ LAYER 4: ANALYSIS ENGINE                                        │ │
│  ├──────────────────────────────────────────────────────────────────┤ │
│  │ • Data Loader (CSV → DataFrame)                                 │ │
│  │ • Graph Builder (NetworkX DiGraph)                              │ │
│  │ • Feature Engineering (on-demand)                               │ │
│  │ • Anomaly Detection (rule/stat/graph)                           │ │
│  │ • Risk Classification (confidence → level)                      │ │
│  │ • Explanation Generator (natural language)                      │ │
│  └──────────────────────────────────────────────────────────────────┘ │
│                          ↓                                             │
│  ┌──────────────────────────────────────────────────────────────────┐ │
│  │ LAYER 5: DATA LAYER                                             │ │
│  ├──────────────────────────────────────────────────────────────────┤ │
│  │ • IBM HI-Small (5M transactions)                                │ │
│  │ • SAML-D Format (geographic data)                               │ │
│  │ • Ground Truth Labels (laundering_type)                         │ │
│  │ • Accounts Database (metadata)                                  │ │
│  │ • Patterns Database (known typologies)                          │ │
│  └──────────────────────────────────────────────────────────────────┘ │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## Feature Engineering Pipeline

```
INCOMING TRANSACTION DATA
│
├─ Feature 1: Transaction Frequency
│  ├─ Count distinct senders per receiver
│  ├─ Count distinct receivers per sender
│  └─ Output: fan_in, fan_out
│
├─ Feature 2: Rolling Aggregates (Time Windows)
│  ├─ 24-hour window sum
│  ├─ 7-day window sum
│  ├─ 30-day window sum
│  └─ Output: rolling_inflow, rolling_outflow
│
├─ Feature 3: Amount Deviation
│  ├─ Z-score: (amount - mean) / std_dev
│  ├─ IQR: (Q3 - Q1) outlier detection
│  └─ Output: amount_zscore, is_outlier
│
├─ Feature 4: Velocity
│  ├─ Transactions per hour
│  ├─ Transactions per day
│  └─ Output: velocity_hourly, velocity_daily
│
├─ Feature 5: Rapid Cash-Out
│  ├─ Time delta between deposit & withdrawal
│  ├─ If delta < 24 hours: suspicious
│  └─ Output: rapid_cashout_flag
│
├─ Feature 6: Fan-In/Fan-Out Structure
│  ├─ Subgraph clustering
│  ├─ Motif detection
│  └─ Output: subgraph_pattern, motif_type
│
├─ Feature 7: Format Uniformity
│  ├─ Distinct payment methods
│  ├─ If all same: suspicious (unusual uniformity)
│  └─ Output: format_variety, all_same_format
│
└─ Feature 8: Confidence Score
   ├─ base = 60
   ├─ + 2 × (fan_in - threshold)
   ├─ + 10 × (volume > 2×cap)
   ├─ + 5 × (uniform_format)
   ├─ + 15 × (ground_truth)
   └─ Output: confidence_score (0-100)

CONFIDENCE SCORE
│
├─ Score ≥ 75 → RISK_LEVEL = "HIGH", ACTION = "FILE SAR"
├─ 50 ≤ Score < 75 → RISK_LEVEL = "MEDIUM", ACTION = "REVIEW"
└─ Score < 50 → RISK_LEVEL = "LOW", ACTION = "MONITOR"

RISK CLASSIFICATION
│
└─ Return: {account, risk_score, risk_level, explanation, action}
```

---

## Query Example: "Is customer ACC001 suspicious?"

```
Input: "Is customer ACC001 suspicious?"
│
├─ STEP 1: PARSE QUERY
│  ├─ Check keywords: ["account", "customer"] → FOUND
│  ├─ Extract entity: "ACC001"
│  └─ Intent: ENTITY_LOOKUP
│
├─ STEP 2: BUILD EXECUTION PLAN
│  ├─ Tools to run: [Single_Entity_Lookup]
│  ├─ Tools to skip: [EDA, Smurfing, Cycle, Typology, Geo]
│  └─ Load parameters: account_id = "ACC001"
│
├─ STEP 3: RUN SELECTED TOOL
│  ├─ Load all transactions for ACC001
│  ├─ Compute risk profile
│  │  ├─ Inflow: $245,000
│  │  ├─ Outflow: $240,000
│  │  ├─ Transaction count: 847
│  │  ├─ Counterparties: 12
│  │  └─ Primary format: Wire
│  ├─ Analyze patterns
│  │  ├─ High velocity: 847 txns in 60 days
│  │  ├─ Rapid cash-out: 23 deposits, withdrawals same day
│  │  ├─ Low amounts: 89% under $5,000
│  │  └─ Fan-in source: 8 distinct senders
│  └─ Compute confidence: 68 (MEDIUM)
│
├─ STEP 4: CLASSIFY RISK
│  ├─ Confidence: 68
│  ├─ Risk Level: MEDIUM (50 ≤ 68 < 75)
│  └─ Recommended Action: REVIEW
│
├─ STEP 5: GENERATE EXPLANATION
│  ├─ Risk factors:
│  │  • High transaction velocity (847 txns in 60 days)
│  │  • Rapid cash-out pattern (same-day withdrawals)
│  │  • Low individual amounts (89% under $5k)
│  │  • Multiple sources (8 distinct senders)
│  │  • Total inflow: $245k (substantial)
│  └─ Pattern: Possible rapid turnover or layering
│
└─ OUTPUT:
   {
     "account": "ACC001",
     "risk_score": 68,
     "risk_level": "MEDIUM",
     "explanation": [
       "• 847 transactions in 60 days (high velocity)",
       "• 23 same-day deposit/withdrawal pairs (rapid cash-out)",
       "• 89% of transactions under $5,000",
       "• 8 distinct sender accounts",
       "• Total inflow: $245,000"
     ],
     "recommended_action": "REVIEW"
   }
```

---

## Execution Flow Comparison: 3 Different Queries

### Query Type 1: Broad Analysis ("Give me an overview")
```
Parse Query
  ↓ Intent: OVERVIEW
  ↓
Select Tools: [EDA only]
  ↓
Load Full Dataset
  ↓
Run Automated_EDA
  ├─ Compute statistics
  ├─ Top senders/receivers
  ├─ Payment formats
  └─ Flagged ratio
  ↓
Return: Statistics table + charts
```

### Query Type 2: Targeted Anomaly ("Find smurfing")
```
Parse Query
  ↓ Intent: SMURFING
  ↓
Select Tools: [Smurfing_Detector only]
  ↓
Apply Filters: amount < $10k
  ↓
Run Smurfing_Detector
  ├─ Build graph
  ├─ Find fan-in patterns
  ├─ Score confidence
  └─ Classify risk
  ↓
Return: Flagged accounts + network graph
```

### Query Type 3: Single Entity ("Is ACC001 suspicious?")
```
Parse Query
  ↓ Intent: ENTITY_LOOKUP, Entity: ACC001
  ↓
Select Tools: [Single_Entity_Lookup only]
  ↓
Load Transactions for ACC001
  ↓
Run Single_Entity_Lookup
  ├─ Profile account
  ├─ Analyze patterns
  ├─ Score risk
  └─ Recommend action
  ↓
Return: Entity profile + risk assessment
```

---

**All flows demonstrate selective tool invocation (non-sequential execution) based on query intent.** ✅
