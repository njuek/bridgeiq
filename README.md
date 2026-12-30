# BridgeIQ: An AI Assistant for Bridge Risk and Maintenance Priorities

Ask questions about 15,000+ Georgia bridges in plain English and get back risk rankings, maps and charts with
the numbers behind them. BridgeIQ is a **ReAct agent** (Claude or GPT-4o) over the FHWA National Bridge
Inventory. It decides which analysis tool to run, reads the result, and repeats until it can answer.

![Bridge risk across Georgia](docs/images/georgia_risk_map.png)

## What you can ask

```
Which is the riskiest bridge in Georgia?
Show me structurally deficient bridges with the highest traffic
How does bridge age affect condition rating?
Plot a risk map of Georgia bridges
What bridges are on the route from Atlanta to Savannah, and how risky are they?
Which county has the most bridges in poor condition?
Do some exploratory analysis on the dataset
```

Example answer (riskiest bridge in the 2022 Georgia inventory):

```
Bridge:     CHESHIRE BRIDGE RD          County:  Fulton County, GA
Structure:  000000012100390             Age:     84 years
Risk score: 76.8 / 100                  Traffic: 19,790 vehicles/day
Condition:  1 / 9 (Imminent Failure)    Status:  Structurally deficient
```

![Bridges along the Atlanta to Savannah corridor](docs/images/corridor_atlanta_savannah.png)

## How it works

```
User question
    │
    ▼
BridgeInfrastructureAgent  (ReAct loop, up to 20 iterations)
    ├── Think    "I need risk scores before I can rank bridges"
    ├── Act      compute_risk_scores(alias="bridges")
    └── Observe  "RISK_SCORE added. Now rank the top 10."
          └── repeat until DONE (or CLARIFY if the question is ambiguous)
```

### Risk score (0–100)

```
RISK_SCORE = 40% × condition   (inverted lowest of deck / superstructure / substructure, 0–9)
           + 25% × age         (years since built or reconstructed, capped at 100)
           + 25% × traffic     (log-scaled average daily traffic)
           + 10% × scour       (scour-critical codes 1–3)
```

A bridge is flagged **structurally deficient** when its lowest component rating is 4 (Poor) or below. The weights
are a transparent heuristic for ranking bridges to review. They are not a calibrated failure-probability model.

### Tools (11)

| Tool | What it does |
|---|---|
| `load_nbi` | Load an NBI CSV, map Kaggle-style column names to standard NBI item codes, and add derived fields |
| `list_datasets` / `inspect_dataset` | Show what's loaded: schema, null rates, sample rows, deficiency counts |
| `compute_risk_scores` | Add the 0–100 `RISK_SCORE` column |
| `top_risk_bridges` | Highest- or lowest-risk N bridges, with a plain-language reason for each |
| `filter_bridges` | Subset by condition, traffic, age, material or risk, saved as a new dataset |
| `analyze` | The LLM writes pandas code, which runs in a sandbox. One automatic retry on error |
| `visualize` | The LLM writes matplotlib/seaborn code, which runs in a sandbox |
| `map_bridges` | Fixed-code geospatial risk map (Plotly, OpenStreetMap/CARTO basemap) |
| `path_risk` | Bridges within a corridor between two Georgia cities, grouped by risk |
| `compare_years` | Join two NBI snapshots on structure number and count degraded, improved and stable bridges *(experimental, see Limitations)* |

### Design decisions

- **Generated code runs in a sandbox.** `SafeCodeExecutor` checks the code's syntax tree for blocked imports and
  calls, runs it under RestrictedPython with a whitelisted namespace (pandas, numpy, matplotlib, seaborn, plus the
  loaded data), and enforces a 30-second timeout. The timeout uses a thread because `SIGALRM` doesn't exist on Windows.
- **Maps are fixed code, not LLM-generated.** Coordinate filtering, basemap and color scale have to be right
  every time, so `map_bridges` and `path_risk` are deterministic. Open-ended charts go through `visualize`.
- **Column normalization.** The Kaggle export names columns like `"27 - Year Built"`. A mapping layer converts
  them to standard NBI codes (`YEAR_BUILT_027`), so every downstream tool uses one vocabulary.
- **Bounded memory.** The last 3 reasoning turns are included as context, so follow-up questions work without the
  prompt growing without limit.
- **Asks when unsure.** For ambiguous questions the agent can return `CLARIFY` with one follow-up question instead
  of guessing.

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env                 # add ANTHROPIC_API_KEY (or OPENAI_API_KEY)
```

Download the [2022 National Bridge Inventory](https://www.kaggle.com/datasets/nationalbridgeinventory/2022-national-bridge-inventory-data)
(Georgia subset) and save it as `data/nbi_2022.csv`. Then run:

```bash
streamlit run app.py                 # web UI at http://localhost:8501
python demo.py --data data/nbi_2022.csv          # or the command-line version (Anthropic)
python demo.py --openai --data data/nbi_2022.csv # command line with OpenAI
```

## Limitations

- **Georgia only.** City lookup for routes and the map bounds are set for Georgia.
- **`path_risk` uses a straight-line corridor**, not road routing. It answers "which bridges are near this route",
  not "which bridges will I drive over".
- **`compare_years` is experimental.** A 2022 vs 2023 test run reported every matched bridge as unchanged, which
  points to a data-alignment problem between the two files. That still needs investigating.
- **Model-written analysis can be wrong.** The agent shows its reasoning and the code it ran, so answers can be checked.

## Project structure

```
app.py                      Streamlit web UI
demo.py                     Command-line interface
bridge_assistant/
  agent.py                  ReAct loop, LLM calls, tool dispatch
  executor.py               Sandboxed code execution
  memory.py                 Sliding-window conversation memory
  prompts.py                System prompt, NBI domain rules, code-generation prompts
  tools/
    dataset.py              Loading, column normalization, derived fields
    risk.py                 Risk scoring, ranking, filtering
    analytics.py            analyze / visualize (LLM-generated code)
    map_tool.py             Geospatial risk map
    path_tool.py            Route-corridor risk
    comparison_tool.py      Year-over-year comparison
```

## Acknowledgements and data

The ReAct agent framework (agent loop, sandboxed executor, analyze/visualize tools) is adapted from a Build Fellowship
analytics-assistant template. The NBI domain logic, risk scoring, map, corridor and comparison tools, and the
Streamlit app were built for this project.

Data: FHWA National Bridge Inventory 2022, Georgia (FIPS 13), 15,034 bridges. NBI data is public domain.
Basemap © CARTO, © OpenStreetMap contributors.

*Kelvin Njue*. A related project, the [Michigan Bridge Condition Warehouse](https://github.com/njuek/michigan-bridge-warehouse),
covers ten years of Michigan inspections in dbt + DuckDB.
