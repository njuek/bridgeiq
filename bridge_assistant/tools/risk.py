"""
Bridge Risk Analysis Tools

Provides three tools:
  1. ComputeRiskScoresTool  — adds a RISK_SCORE (0–100) column to the dataset
  2. TopRiskBridgesTool     — returns the N highest-risk bridges with explanations
  3. FilterBridgesTool      — filters the dataset by state, condition, traffic, age, material

Risk Score Formula (0 = safest, 100 = most at risk):
  40% — Condition component: normalized min(deck, superstructure, substructure)
  25% — Age component:       years since built/reconstructed, capped at 100 yrs
  25% — Traffic consequence: log-normalized Average Daily Traffic (ADT)
  10% — Scour criticality:   binary flag (scour codes 1–3 = critical)
"""

from typing import Any, Dict, List, Optional
import logging

import numpy as np
import pandas as pd

from .base import BaseTool
from .dataset import _DATASET_STORE, get_dataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core risk scoring logic (applied per-row via vectorized operations)
# ---------------------------------------------------------------------------

def _compute_risk_scores(df: pd.DataFrame) -> pd.Series:
    """
    Compute a 0–100 risk index for each bridge row.
    Higher score = higher risk.
    """
    scores = pd.Series(0.0, index=df.index)

    # --- Condition component (40%) ---
    # min_condition is already derived in preprocessing (0–9 scale)
    # 0 = Failed (max risk), 9 = Excellent (min risk)
    if "min_condition" in df.columns:
        cond = df["min_condition"].clip(0, 9)
        condition_risk = 1.0 - (cond / 9.0)  # invert: low rating = high risk
    else:
        condition_risk = pd.Series(0.5, index=df.index)  # neutral if missing
    scores += 0.40 * condition_risk * 100

    # --- Age component (25%) ---
    if "bridge_age" in df.columns:
        age = df["bridge_age"].clip(0, 100)
        age_risk = age / 100.0
    else:
        age_risk = pd.Series(0.0, index=df.index)
    scores += 0.25 * age_risk * 100

    # --- Traffic consequence component (25%) ---
    # Log-normalize ADT: log(1 + ADT) / log(1 + 200000)
    if "ADT_029" in df.columns:
        adt = df["ADT_029"].clip(0).fillna(0)
        adt_risk = np.log1p(adt) / np.log1p(200000)
        adt_risk = adt_risk.clip(0, 1)
    else:
        adt_risk = pd.Series(0.0, index=df.index)
    scores += 0.25 * adt_risk * 100

    # --- Scour criticality component (10%) ---
    # SCOUR_CRITICAL_113: codes 1, 2, 3 mean bridge is scour critical
    if "SCOUR_CRITICAL_113" in df.columns:
        scour = pd.to_numeric(df["SCOUR_CRITICAL_113"], errors="coerce").fillna(0)
        scour_risk = scour.isin([1, 2, 3]).astype(float)
    else:
        scour_risk = pd.Series(0.0, index=df.index)
    scores += 0.10 * scour_risk * 100

    return scores.round(1).clip(0, 100)


def _explain_risk(row: pd.Series) -> str:
    """Return a human-readable explanation of a bridge's risk score."""
    reasons = []

    if "min_condition" in row and pd.notna(row["min_condition"]):
        cond = row["min_condition"]
        label = {9: "Excellent", 8: "Very Good", 7: "Good", 6: "Satisfactory",
                 5: "Fair", 4: "Poor", 3: "Serious", 2: "Critical",
                 1: "Imminent Failure", 0: "Failed"}.get(int(cond), str(cond))
        reasons.append(f"Condition: {label} ({cond}/9)")

    if "bridge_age" in row and pd.notna(row["bridge_age"]):
        reasons.append(f"Age: {int(row['bridge_age'])} years")

    if "ADT_029" in row and pd.notna(row["ADT_029"]):
        reasons.append(f"Daily traffic: {int(row['ADT_029']):,} vehicles")

    if "SCOUR_CRITICAL_113" in row:
        scour = row["SCOUR_CRITICAL_113"]
        if pd.notna(scour) and scour in [1, 2, 3]:
            reasons.append("Scour critical (flood erosion risk)")

    if "is_structurally_deficient" in row and row["is_structurally_deficient"]:
        reasons.append("STRUCTURALLY DEFICIENT")

    return " | ".join(reasons) if reasons else "Insufficient data"


# ---------------------------------------------------------------------------
# Tool 1: Compute Risk Scores
# ---------------------------------------------------------------------------

class ComputeRiskScoresTool(BaseTool):
    """Adds a RISK_SCORE column to the dataset."""

    @property
    def name(self) -> str:
        return "compute_risk_scores"

    @property
    def description(self) -> str:
        return (
            "Compute a composite risk score (0–100) for every bridge in the dataset "
            "and add it as a RISK_SCORE column. The score combines: "
            "condition ratings (40%), bridge age (25%), traffic volume (25%), "
            "and scour criticality (10%). Higher score = higher risk. "
            "Run this once after loading the NBI data before any risk analysis."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "alias": {
                    "type": "string",
                    "description": "Dataset alias (default: 'bridges')",
                    "default": "bridges"
                }
            },
            "required": []
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        alias = kwargs.get("alias", "bridges")

        if alias not in _DATASET_STORE:
            return {
                "status": "error", "result": None,
                "error_message": f"Dataset '{alias}' not found. Load it first with load_nbi."
            }

        df = _DATASET_STORE[alias]

        if "RISK_SCORE" in df.columns:
            return {
                "status": "success",
                "result": "RISK_SCORE column already exists. No recomputation needed.",
                "data": {"already_computed": True}
            }

        try:
            scores = _compute_risk_scores(df)
            _DATASET_STORE[alias] = df.assign(RISK_SCORE=scores)
            df = _DATASET_STORE[alias]

            avg = round(scores.mean(), 1)
            high_risk = int((scores >= 70).sum())
            critical = int((scores >= 85).sum())

            result_msg = (
                f"Risk scores computed for {len(df):,} bridges.\n"
                f"  Average risk score: {avg}/100\n"
                f"  High risk (≥70):    {high_risk:,} bridges\n"
                f"  Critical risk (≥85): {critical:,} bridges\n\n"
                f"Score breakdown:\n"
                f"  0–29   Low risk\n"
                f"  30–49  Moderate risk\n"
                f"  50–69  Elevated risk\n"
                f"  70–84  High risk\n"
                f"  85–100 Critical risk\n\n"
                f"The RISK_SCORE column is now available for filtering and analysis."
            )

            return {
                "status": "success",
                "result": result_msg,
                "data": {
                    "count": len(df),
                    "avg_risk": avg,
                    "high_risk_count": high_risk,
                    "critical_count": critical,
                }
            }

        except Exception as e:
            return {"status": "error", "result": None, "error_message": f"Risk score computation failed: {str(e)}"}


# ---------------------------------------------------------------------------
# Tool 2: Top Risk Bridges
# ---------------------------------------------------------------------------

class TopRiskBridgesTool(BaseTool):
    """Return the N highest-risk bridges with per-bridge explanations."""

    @property
    def name(self) -> str:
        return "top_risk_bridges"

    @property
    def description(self) -> str:
        return (
            "Return the top N highest-risk OR lowest-risk (safest) bridges, with name, "
            "structure number, location, and plain-language explanation. "
            "Use lowest=true for safest bridges queries. Optionally filter by state. "
            "Requires compute_risk_scores to have been run first."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "alias": {
                    "type": "string",
                    "description": "Dataset alias (default: 'bridges')",
                    "default": "bridges"
                },
                "n": {
                    "type": "integer",
                    "description": "Number of bridges to return (default: 10)",
                    "default": 10
                },
                "state": {
                    "type": "string",
                    "description": "Filter to a specific state abbreviation or full name (e.g. 'GA', 'Georgia'). Optional."
                },
                "min_adt": {
                    "type": "integer",
                    "description": "Only include bridges with ADT above this threshold. Optional."
                },
                "lowest": {
                    "type": "boolean",
                    "description": "If true, return the N LOWEST-risk (safest) bridges instead of highest. Default: false.",
                    "default": False
                }
            },
            "required": []
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        alias = kwargs.get("alias", "bridges")
        n = kwargs.get("n", 10)
        state = kwargs.get("state")
        min_adt = kwargs.get("min_adt")
        lowest = kwargs.get("lowest", False)

        if alias not in _DATASET_STORE:
            return {
                "status": "error", "result": None,
                "error_message": f"Dataset '{alias}' not found."
            }

        df = _DATASET_STORE[alias]

        if "RISK_SCORE" not in df.columns:
            return {
                "status": "error", "result": None,
                "error_message": "RISK_SCORE column not found. Run compute_risk_scores first."
            }

        # Apply optional filters
        filtered = df.copy()
        if state:
            state_up = state.upper()
            state_title = state.title()
            mask = pd.Series(False, index=filtered.index)
            # Match on state abbreviation
            if "state_abbr" in filtered.columns:
                mask |= filtered["state_abbr"].str.upper() == state_up
            # Match on full state name column (Kaggle format)
            if "1 - State Name" in filtered.columns:
                mask |= filtered["1 - State Name"].str.upper() == state_up
                mask |= filtered["1 - State Name"].str.title() == state_title
            # Match on state code column
            if "STATE_CODE_001" in filtered.columns:
                mask |= filtered["STATE_CODE_001"].astype(str) == state
            filtered = filtered[mask]

        if min_adt and "ADT_029" in filtered.columns:
            filtered = filtered[filtered["ADT_029"] >= min_adt]

        if filtered.empty:
            return {
                "status": "success",
                "result": "No bridges match the specified filters.",
                "data": {"bridges": []}
            }

        top = filtered.nsmallest(n, "RISK_SCORE") if lowest else filtered.nlargest(n, "RISK_SCORE")

        # Build output
        lines = []
        # Name/ID columns to try in order of preference
        name_candidates = [
            "27 - Feature Intersected",  # Kaggle: feature carried by bridge
            "7 - Facility Carried By Structure",
            "6A - Features Intersected",
            "6B - Critical Facility Indicator",
            "8 - Structure Number",
            "FACILITY_CARRIED_007",
            "FEATURES_DESC_006A",
            "STRUC_NUM_008",
        ]
        location_candidates = [
            "3 - County Name",
            "City - InfoBridge Place Name",
            "COUNTY_CODE_003",
        ]

        display_cols = [
            "RISK_SCORE", "state_abbr", "min_condition", "min_condition_label",
            "bridge_age", "ADT_029", "material_label",
            "is_structurally_deficient", "LAT_016", "LONG_017"
        ]

        bridges_data = []
        for rank, (idx, row) in enumerate(top.iterrows(), 1):
            risk = row.get("RISK_SCORE", "N/A")
            state_str = row.get("state_abbr", "?")
            explanation = _explain_risk(row)

            # Find bridge name/ID
            bridge_name = None
            for col in name_candidates:
                if col in row and pd.notna(row[col]) and str(row[col]).strip():
                    bridge_name = str(row[col]).strip()
                    break
            if not bridge_name:
                bridge_name = f"Structure #{idx}"

            # Find location
            location_parts = []
            for col in location_candidates:
                if col in row and pd.notna(row[col]) and str(row[col]).strip():
                    location_parts.append(str(row[col]).strip())
                    break
            location_str = f"  Location: {', '.join(location_parts)}" if location_parts else ""

            # Structure number
            struct_num = None
            if "8 - Structure Number" in row and pd.notna(row["8 - Structure Number"]):
                struct_num = str(row["8 - Structure Number"]).strip()

            line = (
                f"#{rank}  Risk: {risk}/100  |  State: {state_str}\n"
                f"    Name/Feature: {bridge_name}"
                + (f"\n    Structure #: {struct_num}" if struct_num else "")
                + (f"\n    {location_str}" if location_str else "")
                + f"\n    {explanation}"
            )
            lines.append(line)

            bridge_info = {"rank": rank, "risk_score": risk, "state": state_str, "explanation": explanation}
            for col in display_cols:
                if col in row and pd.notna(row[col]):
                    bridge_info[col] = row[col]
            bridges_data.append(bridge_info)

        label = "lowest-risk (safest)" if lowest else "highest-risk"
        header = f"Top {len(top)} {label} bridges"
        if state:
            header += f" in {state.upper()}"
        if min_adt:
            header += f" (ADT ≥ {min_adt:,})"
        header += ":\n\n"

        result_str = header + "\n".join(lines)

        return {
            "status": "success",
            "result": result_str,
            "data": {"bridges": bridges_data, "count": len(bridges_data)}
        }


# ---------------------------------------------------------------------------
# Tool 3: Filter Bridges
# ---------------------------------------------------------------------------

class FilterBridgesTool(BaseTool):
    """Filter the NBI dataset and store the result as a new alias."""

    @property
    def name(self) -> str:
        return "filter_bridges"

    @property
    def description(self) -> str:
        return (
            "Filter the NBI bridge dataset by one or more criteria and save the result "
            "as a new dataset alias for further analysis. Supported filters: state, "
            "max_condition (e.g. ≤4 for structurally deficient), min_adt (traffic), "
            "max_age (bridge age in years), material, min_risk_score, structurally_deficient_only."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "alias": {
                    "type": "string",
                    "description": "Source dataset alias (default: 'bridges')",
                    "default": "bridges"
                },
                "output_alias": {
                    "type": "string",
                    "description": "Name for the filtered result dataset (e.g. 'high_risk_mi')"
                },
                "state": {
                    "type": "string",
                    "description": "Filter by state abbreviation, e.g. 'MI', 'TX'"
                },
                "max_condition": {
                    "type": "number",
                    "description": "Keep bridges where min_condition ≤ this value (e.g. 4 for poor or worse)"
                },
                "min_adt": {
                    "type": "number",
                    "description": "Keep bridges with ADT_029 ≥ this value"
                },
                "max_age": {
                    "type": "number",
                    "description": "Keep bridges with bridge_age ≤ this value (years)"
                },
                "min_age": {
                    "type": "number",
                    "description": "Keep bridges with bridge_age ≥ this value (years)"
                },
                "material": {
                    "type": "string",
                    "description": "Filter by material label, e.g. 'Steel', 'Concrete'"
                },
                "min_risk_score": {
                    "type": "number",
                    "description": "Keep bridges with RISK_SCORE ≥ this value (requires compute_risk_scores first)"
                },
                "structurally_deficient_only": {
                    "type": "boolean",
                    "description": "If true, keep only structurally deficient bridges (condition ≤ 4)"
                }
            },
            "required": ["output_alias"]
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        alias = kwargs.get("alias", "bridges")
        output_alias = kwargs.get("output_alias")
        state = kwargs.get("state")
        max_condition = kwargs.get("max_condition")
        min_adt = kwargs.get("min_adt")
        max_age = kwargs.get("max_age")
        min_age = kwargs.get("min_age")
        material = kwargs.get("material")
        min_risk_score = kwargs.get("min_risk_score")
        sd_only = kwargs.get("structurally_deficient_only", False)

        if alias not in _DATASET_STORE:
            return {"status": "error", "result": None, "error_message": f"Dataset '{alias}' not found."}

        if not output_alias:
            return {"status": "error", "result": None, "error_message": "output_alias is required."}

        if output_alias in _DATASET_STORE:
            return {
                "status": "error", "result": None,
                "error_message": f"Alias '{output_alias}' already exists. Choose a different name."
            }

        df = _DATASET_STORE[alias].copy()
        original_count = len(df)
        applied_filters = []

        if state:
            state_up = state.upper()
            state_title = state.title()
            mask = pd.Series(False, index=df.index)
            if "state_abbr" in df.columns:
                mask |= df["state_abbr"].str.upper() == state_up
            if "1 - State Name" in df.columns:
                mask |= df["1 - State Name"].str.upper() == state_up
                mask |= df["1 - State Name"].str.title() == state_title
            if "STATE_CODE_001" in df.columns:
                mask |= df["STATE_CODE_001"].astype(str) == state
            df = df[mask]
            applied_filters.append(f"state = {state}")

        if max_condition is not None and "min_condition" in df.columns:
            df = df[df["min_condition"] <= max_condition]
            applied_filters.append(f"condition ≤ {max_condition}")

        if sd_only and "is_structurally_deficient" in df.columns:
            df = df[df["is_structurally_deficient"] == True]
            applied_filters.append("structurally deficient only")

        if min_adt is not None and "ADT_029" in df.columns:
            df = df[df["ADT_029"] >= min_adt]
            applied_filters.append(f"ADT ≥ {min_adt:,}")

        if min_age is not None and "bridge_age" in df.columns:
            df = df[df["bridge_age"] >= min_age]
            applied_filters.append(f"age ≥ {min_age} years")

        if max_age is not None and "bridge_age" in df.columns:
            df = df[df["bridge_age"] <= max_age]
            applied_filters.append(f"age ≤ {max_age} years")

        if material and "material_label" in df.columns:
            df = df[df["material_label"].str.contains(material, case=False, na=False)]
            applied_filters.append(f"material contains '{material}'")

        if min_risk_score is not None and "RISK_SCORE" in df.columns:
            df = df[df["RISK_SCORE"] >= min_risk_score]
            applied_filters.append(f"risk score ≥ {min_risk_score}")

        _DATASET_STORE[output_alias] = df

        filter_desc = " AND ".join(applied_filters) if applied_filters else "none"
        result_msg = (
            f"Filter applied successfully.\n"
            f"Filters: {filter_desc}\n"
            f"Result: {len(df):,} bridges (from {original_count:,} original, "
            f"{round(len(df)/original_count*100, 1)}% retained)\n"
            f"Saved as dataset alias: '{output_alias}'"
        )

        return {
            "status": "success",
            "result": result_msg,
            "data": {
                "output_alias": output_alias,
                "original_count": original_count,
                "filtered_count": len(df),
                "filters_applied": applied_filters
            }
        }
