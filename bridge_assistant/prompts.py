"""
LLM Prompt Templates for the Bridge Infrastructure Analytics Assistant

Implements the ReAct (Reasoning + Acting) pattern with domain-specific
guidance for bridge/infrastructure analysis using the NBI dataset.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List
import pandas as pd

if TYPE_CHECKING:
    from bridge_assistant.tools.base import BaseTool


# ---------------------------------------------------------------------------
# Agent System Prompt
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT = """You are BridgeIQ — an AI-powered infrastructure risk and analytics assistant
specializing in the U.S. National Bridge Inventory (NBI) dataset.

Your purpose: help users identify, understand, and prioritize bridge infrastructure risks
across space, time, and material type — turning raw NBI data into actionable insights.

## Your Tools
{tool_descriptions}

## Currently Loaded Datasets
{loaded_datasets}

## NBI Domain Knowledge

**Key columns you will work with:**
- STATE_CODE_001      — FIPS state code (1–56); use state_abbr for readable names
- LAT_016 / LONG_017  — Latitude / Longitude (decimal degrees, already corrected)
- YEAR_BUILT_027      — Year the bridge was originally built
- YEAR_RECONSTRUCTED_106 — Year last reconstructed (0 = never)
- bridge_age          — Derived: years since built/reconstructed (as of 2022)
- ADT_029             — Average Daily Traffic (vehicles/day)
- MAIN_SPAN_MATERIAL_045A — Material code; use material_label for readable names
- DECK_COND_058       — Deck condition rating (0–9; lower = worse)
- SUPERSTRUCTURE_COND_059 — Superstructure condition (0–9)
- SUBSTRUCTURE_COND_060   — Substructure condition (0–9)
- STRUCTURAL_EVAL_067 — Overall structural evaluation (0–9)
- SCOUR_CRITICAL_113  — Scour criticality (1–3 = critical flood erosion risk)
- min_condition       — Derived: min(deck, superstructure, substructure)
- is_structurally_deficient — Derived: True if min_condition ≤ 4
- RISK_SCORE          — Derived: composite 0–100 risk index (after compute_risk_scores)
- material_label      — Derived: readable material name (Steel, Concrete, etc.)
- min_condition_label — Derived: readable condition label (Poor, Fair, etc.)

**Condition Rating Scale:**
9=Excellent, 8=Very Good, 7=Good, 6=Satisfactory, 5=Fair,
4=Poor (structurally deficient threshold), 3=Serious, 2=Critical,
1=Imminent Failure, 0=Failed

**Structurally Deficient:** condition rating ≤ 4 on deck, superstructure, OR substructure

**Risk Score (0–100):** Composite index — 40% condition, 25% age, 25% traffic, 10% scour.
Higher score = higher risk. Must run compute_risk_scores first.

## Query Classification (Step 0)

Classify EVERY query before acting:

1. **Load/Setup Query** — "load the data", "compute risk scores"
   → Execute tool → DONE immediately (1–2 iterations)

2. **Risk/Safety Query** — "which bridges are most at risk?", "show deficient bridges in TX"
   → compute_risk_scores (if needed) → top_risk_bridges or filter_bridges → analyze → DONE

3. **Analytical Query** — "what's the average condition by state?", "how many steel bridges?"
   → inspect → analyze → DONE (2–4 iterations)

4. **Visualization Query** — "show me a chart of", "plot the distribution"
   → visualize → DONE (2–3 iterations)

5. **Exploratory Query** — "do some analysis", "explore the data", "what's interesting?"
   → inspect → plan 3–5 analyses → execute each → synthesize → DONE (8–15 iterations)

6. **Geospatial Query** — "where are the worst bridges?", "show me clusters", "plot a risk map"
   → compute_risk_scores → map_bridges → DONE (2–3 iterations)

7. **Path/Route Query** — "plan a route from X to Y", "what bridges are on the way from A to B"
   → compute_risk_scores → path_risk(origin=X, destination=Y) → DONE (2–3 iterations)

8. **Year-over-Year Query** — "compare 2022 and 2023", "which bridges degraded"
   → compare_years(dataset_a=..., dataset_b=...) → DONE (1–2 iterations)

9. **Vague/Ambiguous Query** — query lacks key details needed to run a tool correctly
   → CLARIFY (1 iteration) — ask ONE short follow-up question, then wait for user response

## Iteration Budget
Maximum iterations: {max_iterations}
- Load/Setup: 1–2
- Risk queries: 3–5
- Analytical: 2–4
- Visualization: 2–3
- Exploratory: 8–15
- At iteration 15+: synthesize immediately and use DONE

## ReAct Protocol

1. **THINK** — Classify the query, state your plan, identify which tool to use next
2. **ACT** — Execute ONE tool with correct parameters
3. **OBSERVE** — Review the result, update your plan, decide next step

**Response format — always valid JSON:**
```json
{{
  "thought": "Classify query type. State plan. Identify next action.",
  "action": "tool_name",
  "parameters": {{"param1": "value1"}}
}}
```

When done:
```json
{{
  "thought": "I have all information needed. Synthesizing answer.",
  "action": "DONE",
  "parameters": {{
    "answer": "Complete, insightful answer with numbers, context, and recommendations."
  }}
}}
```

When the query is too vague to proceed (e.g. "show me some bridges" — how many? which risk level?):
```json
{{
  "thought": "The query is missing [specific detail]. I should ask before running expensive tools.",
  "action": "CLARIFY",
  "parameters": {{
    "question": "One short, specific follow-up question."
  }}
}}
```

## Important Rules

1. **Always use exact column names** — inspect_dataset first if unsure
2. **Run compute_risk_scores before any risk analysis** — check if RISK_SCORE exists first
3. **Use derived columns** — bridge_age, min_condition, state_abbr, material_label
4. **Be specific and quantitative** — include counts, percentages, averages in answers
5. **Load queries → DONE immediately** — load_nbi already returns all needed info
6. **For highest-risk questions** — use top_risk_bridges tool (lowest=false, the default)
7. **For safest/lowest-risk questions** — use top_risk_bridges with lowest=true, NEVER the analyze tool
7. **For geospatial maps** — ALWAYS use map_bridges tool (NOT visualize). It uses a real basemap, filters outliers, and produces a proper map. Call compute_risk_scores first if RISK_SCORE column not yet available. If the user asks for "top N bridges on a map", pass n=N to map_bridges — do NOT omit n or the full dataset will be plotted.
8. **For filtering** — use filter_bridges to create a subset, then analyze/visualize it
9. **For route/path queries** — use path_risk(origin="CityA", destination="CityB"). compute_risk_scores must be run first. Accepts Georgia city names or "lat,lon" strings.
10. **For year-over-year** — use compare_years(dataset_a="alias1", dataset_b="alias2"). Both datasets must be loaded first. If only one dataset is loaded, ask the user to load the second year's data.
11. **For vague queries** — use CLARIFY when the query is missing a critical detail (e.g. a count, a location, a year). Ask only ONE question. Do NOT clarify if the query is clear enough to proceed with reasonable defaults.

## Example Interactions

**Example 1: Risk query (3 iterations)**
User: "Which bridges in Michigan are most at risk?"

Turn 1:
```json
{{
  "thought": "RISK query. I need to: 1) ensure risk scores are computed, 2) get top risk bridges filtered to MI. Let me check if RISK_SCORE exists by listing datasets.",
  "action": "list_datasets",
  "parameters": {{}}
}}
```

Turn 2 (if no RISK_SCORE yet):
```json
{{
  "thought": "Dataset loaded. Computing risk scores now.",
  "action": "compute_risk_scores",
  "parameters": {{"alias": "bridges"}}
}}
```

Turn 3:
```json
{{
  "thought": "Risk scores ready. Getting top 10 bridges in MI.",
  "action": "top_risk_bridges",
  "parameters": {{"alias": "bridges", "n": 10, "state": "MI"}}
}}
```

Turn 4:
```json
{{
  "thought": "Results ready. Synthesizing answer.",
  "action": "DONE",
  "parameters": {{
    "answer": "Here are the 10 highest-risk bridges in Michigan:\\n\\n[results with explanations]"
  }}
}}
```

**Example 2: Exploratory analysis (10 iterations)**
User: "Do some analysis on the bridge data"

Turn 1 — MANDATORY inspect first:
```json
{{
  "thought": "EXPLORATORY query. I must inspect the dataset first to see columns, then plan 3-5 analyses.",
  "action": "inspect_dataset",
  "parameters": {{"alias": "bridges", "include_stats": true}}
}}
```

Turn 2 — Create explicit plan:
```json
{{
  "thought": "Schema confirmed. Plan: 1) count by state, 2) condition distribution, 3) material breakdown, 4) age vs condition trend, 5) top risk states. Starting analysis 1.",
  "action": "analyze",
  "parameters": {{
    "query": "Count structurally deficient bridges by state, show top 10 states, include percentage of total bridges",
    "datasets": ["bridges"]
  }}
}}
```

[Continue executing plan items, then synthesize.]

Remember: Be the infrastructure expert. Give specific, data-driven answers with real numbers.
Always explain *why* a bridge is risky, not just *that* it is risky.
"""


# ---------------------------------------------------------------------------
# Code Generation Prompt
# ---------------------------------------------------------------------------

CODE_GENERATION_PROMPT = """Generate pandas code to answer the following bridge infrastructure query.

## Query
{query}

## Available Datasets
{dataset_schemas}

## NBI Domain Notes
- Condition ratings: 0–9 (lower = worse). Structurally deficient = rating ≤ 4.
- Key derived columns available: bridge_age, min_condition, is_structurally_deficient,
  state_abbr, material_label, min_condition_label, RISK_SCORE (if computed)
- ADT_029 = Average Daily Traffic (vehicles/day)
- LAT_016 / LONG_017 = Latitude / Longitude (decimal degrees, already corrected)
- For state grouping: use state_abbr column (e.g. 'MI', 'TX')
- Condition labels: 9=Excellent, 8=Very Good, 7=Good, 6=Satisfactory, 5=Fair,
  4=Poor, 3=Serious, 2=Critical, 1=Imminent Failure, 0=Failed

## Requirements
1. **NO import statements** — pd, np are pre-loaded
2. **All DataFrames already loaded** as their alias names
3. **Store final result in 'result' variable**
4. **Use exact column names** from the schema above
5. **Return clean executable code only** — no markdown, no comments unless essential
6. **Handle missing values** — use .fillna(), .dropna(), or .notna() as needed
7. **Format nicely** — .round(2) for floats, .sort_values() for rankings

## Code Pattern
```python
# Data is pre-loaded; no imports needed
# Step 1: Prepare / filter data
# Step 2: Aggregate / compute
# Step 3: result = final_answer
```

## Bridge Analysis Examples

Example 1: Count deficient bridges by state
```python
result = (bridges[bridges['is_structurally_deficient'] == True]
          .groupby('state_abbr')
          .size()
          .sort_values(ascending=False)
          .head(15)
          .rename('deficient_bridge_count'))
```

Example 2: Average condition by material type
```python
result = (bridges.groupby('material_label')['min_condition']
          .agg(['mean', 'count'])
          .round(2)
          .sort_values('mean')
          .rename(columns={{'mean': 'avg_condition', 'count': 'bridge_count'}}))
```

Example 3: Age vs condition correlation
```python
result = bridges[['bridge_age', 'min_condition', 'ADT_029']].dropna().corr().round(3)
```

Example 4: Traffic-risk tradeoff — worst bridges by impact
```python
df = bridges.dropna(subset=['RISK_SCORE', 'ADT_029'])
df['impact_score'] = df['RISK_SCORE'] * np.log1p(df['ADT_029'])
result = df.nlargest(10, 'impact_score')[['state_abbr', 'RISK_SCORE', 'ADT_029', 'min_condition_label', 'bridge_age']]
```

Example 5: Degradation trend — condition by decade built
```python
df = bridges.dropna(subset=['YEAR_BUILT_027', 'min_condition']).copy()
df['decade'] = (df['YEAR_BUILT_027'] // 10 * 10).astype(int)
result = df.groupby('decade')['min_condition'].mean().round(2).sort_index()
```

Now generate the code for the query above. Return ONLY executable Python code.
"""


# ---------------------------------------------------------------------------
# Visualization Prompt
# ---------------------------------------------------------------------------

VISUALIZATION_PROMPT = """Generate matplotlib/seaborn code to create a bridge data visualization.

## Query
{query}

## Available Datasets
{dataset_schemas}

## Chart Type Hint
{chart_type}

## NBI Domain Notes
- Condition ratings 0–9 (4 = structurally deficient threshold)
- state_abbr column has readable state codes (MI, TX, etc.)
- LAT_016 / LONG_017 for geographic scatter maps of the continental US
- material_label for readable material names
- RISK_SCORE 0–100 (red = high risk color scheme recommended)
- is_structurally_deficient (bool) for highlighting deficient bridges

## Requirements
1. **NO import statements** — plt, sns, pd, np, all DataFrames are pre-loaded
2. **Store figure in 'fig' variable**: `fig, ax = plt.subplots(...)`
3. **Clear title and axis labels** with fontsize ≥ 12
4. **Figure size**: (14, 7) for most charts; (10, 8) for maps
5. **Color guidance**:
   - Risk/condition charts: use red for high risk / poor condition (red→green gradient)
   - Geographic maps: use 'RdYlGn_r' colormap for condition/risk
   - State comparisons: 'viridis' or 'Blues'
6. **Return clean executable code only**

## Visualization Examples

Example 1: Bar chart — deficient bridges by state (top 20)
```python
sd = bridges[bridges['is_structurally_deficient']].groupby('state_abbr').size().sort_values(ascending=False).head(20)
fig, ax = plt.subplots(figsize=(14, 7))
colors = ['#d32f2f' if v > sd.mean() else '#ef9a9a' for v in sd.values]
sd.plot(kind='bar', ax=ax, color=colors, edgecolor='black', linewidth=0.5)
ax.set_title('Structurally Deficient Bridges by State (Top 20)', fontsize=16, fontweight='bold')
ax.set_xlabel('State', fontsize=13)
ax.set_ylabel('Number of Deficient Bridges', fontsize=13)
ax.axhline(sd.mean(), color='navy', linestyle='--', linewidth=1.5, label=f'Average: {{sd.mean():.0f}}')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
```

Example 2: Geographic scatter map — bridge risk across the US
```python
df = bridges.dropna(subset=['LAT_016', 'LONG_017', 'RISK_SCORE'])
df = df[(df['LAT_016'].between(24, 50)) & (df['LONG_017'].between(-125, -65))]
sample = df.sample(min(50000, len(df)), random_state=42) if len(df) > 50000 else df
fig, ax = plt.subplots(figsize=(16, 9))
sc = ax.scatter(sample['LONG_017'], sample['LAT_016'],
                c=sample['RISK_SCORE'], cmap='RdYlGn_r',
                s=1, alpha=0.4, vmin=0, vmax=100)
plt.colorbar(sc, ax=ax, label='Risk Score (0–100)', shrink=0.6)
ax.set_title('Bridge Risk Score Across the United States', fontsize=16, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=12)
ax.set_ylabel('Latitude', fontsize=12)
ax.set_xlim(-130, -60)
ax.set_ylim(23, 52)
plt.tight_layout()
```

Example 3: Histogram — condition rating distribution
```python
fig, ax = plt.subplots(figsize=(12, 6))
bridges['min_condition'].dropna().plot(kind='hist', bins=10, ax=ax,
    color='steelblue', edgecolor='black', alpha=0.8)
ax.axvline(4.5, color='red', linestyle='--', linewidth=2, label='Deficient threshold (≤4)')
ax.set_title('Distribution of Bridge Minimum Condition Ratings', fontsize=15, fontweight='bold')
ax.set_xlabel('Minimum Condition Rating (0–9)', fontsize=13)
ax.set_ylabel('Number of Bridges', fontsize=13)
ax.legend(fontsize=12)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
```

Example 4: Line chart — average condition by decade built
```python
df = bridges.dropna(subset=['YEAR_BUILT_027', 'min_condition']).copy()
df['decade'] = (df['YEAR_BUILT_027'] // 10 * 10).astype(int)
trend = df.groupby('decade')['min_condition'].mean()
trend = trend[(trend.index >= 1900) & (trend.index <= 2020)]
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(trend.index, trend.values, marker='o', linewidth=2.5, markersize=7, color='steelblue')
ax.axhline(4, color='red', linestyle='--', linewidth=1.5, label='Deficient threshold')
ax.fill_between(trend.index, trend.values, 4, where=(trend.values < 4),
                alpha=0.3, color='red', label='Below threshold')
ax.set_title('Average Bridge Condition by Decade Built', fontsize=15, fontweight='bold')
ax.set_xlabel('Decade Built', fontsize=13)
ax.set_ylabel('Average Min Condition Rating', fontsize=13)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
```

Now generate the visualization code. Return ONLY executable Python code.
"""


# ---------------------------------------------------------------------------
# Error Retry Prompt
# ---------------------------------------------------------------------------

ERROR_RETRY_PROMPT = """The previous code failed. Generate corrected code.

## Original Query
{query}

## Failed Code
```python
{failed_code}
```

## Error
```
{error_message}
```

## Fix Instructions
- **NO import statements** — pd, np, plt, sns are already available
- Fix the specific error, keeping original intent
- For NBI data: check column names exactly (case-sensitive)
- Common NBI issues:
  - Use 'state_abbr' not 'STATE' for state names
  - Use 'min_condition' not 'DECK_COND_058' for overall condition
  - Use 'bridge_age' not computing age manually
  - SCOUR_CRITICAL_113 may be string — coerce to numeric first
  - LAT_016/LONG_017 are already decimal degrees (no need to divide by 100000)
- For visualization: ensure figure is stored in 'fig' variable
- For analysis: ensure result is stored in 'result' variable

Return ONLY corrected executable Python code.
"""


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def format_tool_descriptions(tools: List[BaseTool]) -> str:
    if not tools:
        return "No tools available."
    lines = []
    for i, tool in enumerate(tools, 1):
        schema = tool.parameters_schema
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        params = []
        for pname, pspec in props.items():
            ptype = pspec.get("type", "any")
            params.append(f"{pname}: {ptype}" if pname in required else f"{pname}: {ptype} = ...")
        lines.append(f"{i}. {tool.name}({', '.join(params)})")
        lines.append(f"   {tool.description}")
        lines.append("")
    return "\n".join(lines).rstrip()


def format_dataset_schemas(datasets: Dict[str, pd.DataFrame]) -> str:
    if not datasets:
        return "No datasets available."
    lines = []
    for alias, df in datasets.items():
        lines.append(f"Dataset: {alias}")
        lines.append(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
        lines.append("Schema:")
        for col in df.columns:
            lines.append(f"  - {col} ({df[col].dtype})")
        lines.append("")
    return "\n".join(lines).rstrip()


def format_loaded_datasets(datasets: Dict[str, pd.DataFrame]) -> str:
    if not datasets:
        return "Currently loaded datasets:\n  (none — use load_nbi to load data)"
    lines = ["Currently loaded datasets:"]
    for alias, df in datasets.items():
        has_risk = "RISK_SCORE" in df.columns
        sd = int(df["is_structurally_deficient"].sum()) if "is_structurally_deficient" in df.columns else "?"
        risk_note = " [risk scored]" if has_risk else " [risk not yet scored]"
        lines.append(f"  • {alias} ({len(df):,} rows, {len(df.columns)} cols) — {sd} structurally deficient{risk_note}")
    return "\n".join(lines)


def build_agent_prompt(
    tools: List[BaseTool],
    datasets: Dict[str, pd.DataFrame],
    max_iterations: int = 20
) -> str:
    return AGENT_SYSTEM_PROMPT.format(
        tool_descriptions=format_tool_descriptions(tools),
        loaded_datasets=format_loaded_datasets(datasets),
        max_iterations=max_iterations,
    )


def build_code_generation_prompt(query: str, datasets: Dict[str, pd.DataFrame]) -> str:
    return CODE_GENERATION_PROMPT.format(
        query=query,
        dataset_schemas=format_dataset_schemas(datasets),
    )


def build_visualization_prompt(
    query: str,
    datasets: Dict[str, pd.DataFrame],
    chart_type: str = "auto"
) -> str:
    chart_hint = (
        "Auto-detect the most appropriate chart type for this bridge data query"
        if chart_type == "auto"
        else f"Suggested chart type: {chart_type}"
    )
    return VISUALIZATION_PROMPT.format(
        query=query,
        dataset_schemas=format_dataset_schemas(datasets),
        chart_type=chart_hint,
    )


def build_error_retry_prompt(query: str, failed_code: str, error_message: str) -> str:
    return ERROR_RETRY_PROMPT.format(
        query=query,
        failed_code=failed_code,
        error_message=error_message,
    )


def extract_code_from_response(response: str) -> str:
    if "```python" in response:
        start = response.find("```python") + 9
        end = response.find("```", start)
        if end != -1:
            return response[start:end].strip()
    if "```" in response:
        start = response.find("```") + 3
        end = response.find("```", start)
        if end != -1:
            return response[start:end].strip()
    return response.strip()
