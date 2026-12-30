"""
NBI Dataset Management Tools

Handles loading, preprocessing, listing, and inspecting the
2022 National Bridge Inventory (NBI) dataset.

Key NBI columns used throughout:
  STATE_CODE_001      - FIPS state code (1–56)
  LAT_016             - Latitude  (stored as degrees × 100000 in raw NBI)
  LONG_017            - Longitude (stored as degrees × 100000, negative)
  YEAR_BUILT_027      - Year bridge was originally built
  ADT_029             - Average Daily Traffic
  STRUCTURE_LEN_MT_049- Bridge length in meters
  MAIN_SPAN_MATERIAL_045A - Main span material code
  DECK_COND_058       - Deck condition rating (0–9)
  SUPERSTRUCTURE_COND_059 - Superstructure condition (0–9)
  SUBSTRUCTURE_COND_060   - Substructure condition (0–9)
  STRUCTURAL_EVAL_067 - Overall structural evaluation (0–9)
  YEAR_RECONSTRUCTED_106  - Year last reconstructed (0 = never)
  SCOUR_CRITICAL_113  - Scour criticality code
"""

from typing import Any, Dict
import pandas as pd
import numpy as np
from pathlib import Path

from .base import BaseTool


# ---------------------------------------------------------------------------
# Kaggle NBI column name → standard NBI code mapping
# The 2022 Kaggle dataset names columns like "27 - Year Built" instead of YEAR_BUILT_027
# ---------------------------------------------------------------------------
_KAGGLE_COL_MAP = {
    # Location
    "1 - State Code":                    "STATE_CODE_001",
    "3 - County Code":                   "COUNTY_CODE_003",
    "16 - Latitude (decimal)":           "LAT_016",
    "17 - Longitude (decimal)":          "LONG_017",
    # Construction
    "27 - Year Built":                   "YEAR_BUILT_027",
    "29 - Average Daily Traffic":        "ADT_029",
    "43A - Main Span Material":          "MAIN_SPAN_MATERIAL_045A",
    "45A - Main Span Material":          "MAIN_SPAN_MATERIAL_045A",
    "49 - Structure Length (m.)":        "STRUCTURE_LEN_MT_049",
    # Conditions
    "58 - Deck Condition":               "DECK_COND_058",
    "59 - Superstructure Condition":     "SUPERSTRUCTURE_COND_059",
    "60 - Substructure Condition":       "SUBSTRUCTURE_COND_060",
    "62 - Culvert Condition":            "CULVERT_COND_062",
    "67 - Structural Evaluation":        "STRUCTURAL_EVAL_067",
    # Reconstruction / scour / traffic
    "106 - Year Reconstructed":          "YEAR_RECONSTRUCTED_106",
    "113 - Scour Critical Bridges":      "SCOUR_CRITICAL_113",
    "114 - Future Average Daily Traffic":"FUTURE_ADT_114",
}


def _normalize_nbi_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename Kaggle-format NBI columns to standard NBI item-code names.
    If the dataset already uses standard names (e.g. YEAR_BUILT_027), skip.
    Also handles partial / fuzzy matches on item number prefix.
    """
    # Already in standard format
    if "YEAR_BUILT_027" in df.columns:
        return df

    # Direct match on known Kaggle names
    rename = {k: v for k, v in _KAGGLE_COL_MAP.items() if k in df.columns}

    # Fuzzy fallback: match on leading item number (e.g. "58 - ...")
    _item_to_code = {
        "16": "LAT_016", "17": "LONG_017",
        "27": "YEAR_BUILT_027", "29": "ADT_029",
        "49": "STRUCTURE_LEN_MT_049",
        "58": "DECK_COND_058", "59": "SUPERSTRUCTURE_COND_059",
        "60": "SUBSTRUCTURE_COND_060", "62": "CULVERT_COND_062",
        "67": "STRUCTURAL_EVAL_067",
        "106": "YEAR_RECONSTRUCTED_106", "113": "SCOUR_CRITICAL_113",
        "114": "FUTURE_ADT_114",
    }
    for col in df.columns:
        if col in rename:
            continue
        parts = col.split(" - ", 1)
        if len(parts) == 2:
            item_num = parts[0].strip()
            desc = parts[1].lower()
            # State code: item "1" + "code"
            if item_num == "1" and "code" in desc and "state" in desc:
                rename[col] = "STATE_CODE_001"
            # County code: item "3" + "code"
            elif item_num == "3" and "code" in desc and "county" in desc:
                rename[col] = "COUNTY_CODE_003"
            # Material: item starts with "43" or "45"
            elif item_num in ("43A", "45A", "43", "45") and "material" in desc:
                rename[col] = "MAIN_SPAN_MATERIAL_045A"
            elif item_num in _item_to_code:
                rename[col] = _item_to_code[item_num]

    if rename:
        df = df.rename(columns=rename)

    return df


# ---------------------------------------------------------------------------
# Global in-memory store
# ---------------------------------------------------------------------------
_DATASET_STORE: Dict[str, pd.DataFrame] = {}

# FIPS state code → state abbreviation
_STATE_MAP = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT",
    10: "DE", 11: "DC", 12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL",
    18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD",
    25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE",
    32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND",
    39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD",
    47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV",
    55: "WI", 56: "WY",
}

# Material code → readable label
_MATERIAL_MAP = {
    1: "Concrete", 2: "Concrete Continuous", 3: "Steel", 4: "Steel Continuous",
    5: "Prestressed Concrete", 6: "Prestressed Concrete Continuous",
    7: "Wood/Timber", 8: "Masonry", 9: "Aluminum/Wrought Iron", 0: "Other/Unknown",
}

# Condition rating → label
_CONDITION_MAP = {
    9: "Excellent", 8: "Very Good", 7: "Good", 6: "Satisfactory",
    5: "Fair", 4: "Poor", 3: "Serious", 2: "Critical",
    1: "Imminent Failure", 0: "Failed",
}


def _preprocess_nbi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise a raw NBI DataFrame.
    First normalises Kaggle-format column names to standard NBI codes, then:
    - Coerce condition columns to numeric (replacing 'N' with NaN)
    - Fix latitude / longitude if stored as integer × 100000
    - Add helper columns: state_abbr, material_label, condition_label,
      bridge_age, is_structurally_deficient, min_condition
    """
    df = df.copy()

    # --- Step 0: Normalise Kaggle-format column names ---
    df = _normalize_nbi_columns(df)

    # --- Carry over readable state name if available ---
    if "state_abbr" not in df.columns and "1 - State Name" in df.columns:
        # Map full state names to abbreviations
        _name_to_abbr = {v2: v1 for v1, v2 in {
            "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas",
            "CA": "California", "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware",
            "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii",
            "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
            "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine",
            "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
            "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska",
            "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
            "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
            "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
            "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas",
            "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
            "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
        }.items()}
        df["state_abbr"] = df["1 - State Name"].map(_name_to_abbr).fillna(df["1 - State Name"].str[:2].str.upper())

    # --- Condition columns: coerce to numeric ---
    condition_cols = [
        "DECK_COND_058", "SUPERSTRUCTURE_COND_059",
        "SUBSTRUCTURE_COND_060", "CULVERT_COND_062",
        "STRUCTURAL_EVAL_067",
    ]
    for col in condition_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- Lat / Lon: some NBI files store as integer × 100000 ---
    for coord_col in ("LAT_016", "LONG_017"):
        if coord_col in df.columns:
            df[coord_col] = pd.to_numeric(df[coord_col], errors="coerce")
            # Detect integer encoding (typical lat > 900000)
            median_val = df[coord_col].abs().median()
            if median_val > 900:
                df[coord_col] = df[coord_col] / 100000
            # Longitude should be negative for continental US
            if coord_col == "LONG_017":
                df[coord_col] = -df[coord_col].abs()

    # --- ADT: coerce to numeric ---
    if "ADT_029" in df.columns:
        df["ADT_029"] = pd.to_numeric(df["ADT_029"], errors="coerce").fillna(0)

    # --- Year built / reconstructed ---
    for yr_col in ("YEAR_BUILT_027", "YEAR_RECONSTRUCTED_106"):
        if yr_col in df.columns:
            df[yr_col] = pd.to_numeric(df[yr_col], errors="coerce")

    # --- Derived: bridge age (using reconstruction year if available) ---
    dataset_year = 2022
    if "YEAR_BUILT_027" in df.columns:
        effective_year = df.get("YEAR_RECONSTRUCTED_106", pd.Series(0, index=df.index))
        effective_year = effective_year.fillna(0).replace(0, np.nan)
        year_for_age = effective_year.fillna(df["YEAR_BUILT_027"])
        df["bridge_age"] = dataset_year - year_for_age

    # --- Derived: minimum structural condition ---
    cond_core = ["DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060"]
    available_core = [c for c in cond_core if c in df.columns]
    if available_core:
        df["min_condition"] = df[available_core].min(axis=1)

    # --- Derived: structurally deficient flag ---
    if "min_condition" in df.columns:
        df["is_structurally_deficient"] = df["min_condition"] <= 4

    # --- Derived: state abbreviation ---
    if "STATE_CODE_001" in df.columns:
        df["STATE_CODE_001"] = pd.to_numeric(df["STATE_CODE_001"], errors="coerce")
        df["state_abbr"] = df["STATE_CODE_001"].map(_STATE_MAP).fillna("Unknown")

    # --- Derived: material label ---
    mat_col = "MAIN_SPAN_MATERIAL_045A"
    if mat_col not in df.columns:
        mat_col = "MAIN_UNIT_MATERIAL_045A"
    if mat_col in df.columns:
        df["material_label"] = pd.to_numeric(df[mat_col], errors="coerce").map(_MATERIAL_MAP).fillna("Unknown")

    # --- Derived: min condition label ---
    if "min_condition" in df.columns:
        df["min_condition_label"] = df["min_condition"].map(_CONDITION_MAP).fillna("Unknown")

    return df


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class LoadNBITool(BaseTool):
    """Load the NBI CSV dataset with automatic preprocessing."""

    @property
    def name(self) -> str:
        return "load_nbi"

    @property
    def description(self) -> str:
        return (
            "Load the National Bridge Inventory (NBI) CSV file into memory. "
            "Automatically preprocesses condition ratings, lat/lon, age, and "
            "adds helper columns (state_abbr, material_label, min_condition, "
            "is_structurally_deficient). Use this before any analysis."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the NBI CSV file (e.g. data/nbi_2022.csv)"
                },
                "alias": {
                    "type": "string",
                    "description": "Short name to reference this dataset (default: 'bridges')",
                    "default": "bridges"
                },
                "sample_size": {
                    "type": "integer",
                    "description": "If set, load only this many rows (useful for testing)"
                }
            },
            "required": ["file_path"]
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        file_path = kwargs.get("file_path")
        alias = kwargs.get("alias", "bridges")
        sample_size = kwargs.get("sample_size")

        if not file_path:
            return {"status": "error", "result": None, "error_message": "file_path is required"}

        path = Path(file_path)
        if not path.exists():
            return {"status": "error", "result": None, "error_message": f"File not found: {file_path}"}

        if alias in _DATASET_STORE:
            return {
                "status": "error", "result": None,
                "error_message": f"Alias '{alias}' already in use. Choose a different alias."
            }

        try:
            nrows = sample_size if sample_size else None
            df = pd.read_csv(file_path, nrows=nrows, low_memory=False)

            if df.empty:
                return {"status": "error", "result": None, "error_message": "CSV file is empty"}

            df = _preprocess_nbi(df)
            _DATASET_STORE[alias] = df

            memory_mb = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
            sd_count = int(df["is_structurally_deficient"].sum()) if "is_structurally_deficient" in df.columns else "N/A"

            result_msg = (
                f"Successfully loaded NBI dataset as '{alias}'.\n"
                f"- {len(df):,} bridges | {len(df.columns)} columns\n"
                f"- Memory: {memory_mb} MB\n"
                f"- Structurally deficient bridges: {sd_count}\n"
                f"- Key derived columns added: bridge_age, min_condition, "
                f"is_structurally_deficient, state_abbr, material_label\n\n"
                f"Sample columns: {', '.join(df.columns[:12].tolist())}..."
            )

            return {
                "status": "success",
                "result": result_msg,
                "data": {
                    "alias": alias,
                    "rows": len(df),
                    "columns": len(df.columns),
                    "memory_mb": memory_mb,
                    "structurally_deficient": sd_count,
                }
            }

        except Exception as e:
            return {"status": "error", "result": None, "error_message": f"Failed to load NBI data: {str(e)}"}


class ListDatasetsTool(BaseTool):
    """List all currently loaded datasets."""

    @property
    def name(self) -> str:
        return "list_datasets"

    @property
    def description(self) -> str:
        return "List all currently loaded datasets with row counts and memory usage."

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    def execute(self, **kwargs) -> Dict[str, Any]:
        if not _DATASET_STORE:
            return {
                "status": "success",
                "result": "No datasets loaded. Use load_nbi to load the NBI dataset.",
                "data": {"datasets": [], "count": 0}
            }

        datasets = []
        total_mem = 0.0
        for alias, df in _DATASET_STORE.items():
            mem = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
            total_mem += mem
            datasets.append({"alias": alias, "rows": len(df), "columns": len(df.columns), "memory_mb": mem})

        result_msg = f"Loaded datasets ({len(datasets)}, {round(total_mem, 2)} MB total):\n"
        for ds in datasets:
            result_msg += f"  • '{ds['alias']}': {ds['rows']:,} rows, {ds['columns']} columns ({ds['memory_mb']} MB)\n"

        return {"status": "success", "result": result_msg.strip(), "data": {"datasets": datasets, "count": len(datasets)}}


class InspectDatasetTool(BaseTool):
    """Inspect schema, null counts, and sample rows of a dataset."""

    @property
    def name(self) -> str:
        return "inspect_dataset"

    @property
    def description(self) -> str:
        return (
            "Get detailed schema, null counts, data types, and sample rows for a dataset. "
            "Also shows NBI-specific summary (structurally deficient count, states covered, "
            "condition distributions). Use before writing analysis code."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "alias": {"type": "string", "description": "Dataset alias to inspect"},
                "include_stats": {
                    "type": "boolean",
                    "description": "Include numeric column statistics (default: True)"
                }
            },
            "required": ["alias"]
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        alias = kwargs.get("alias")
        include_stats = kwargs.get("include_stats", True)

        if not alias:
            return {"status": "error", "result": None, "error_message": "alias is required"}

        if alias not in _DATASET_STORE:
            available = list(_DATASET_STORE.keys())
            return {
                "status": "error", "result": None,
                "error_message": f"Dataset '{alias}' not found. Available: {available or 'none'}"
            }

        df = _DATASET_STORE[alias]
        null_counts = df.isnull().sum()
        total = len(df)

        schema = []
        for col in df.columns:
            nc = int(null_counts[col])
            schema.append({
                "name": col,
                "dtype": str(df[col].dtype),
                "null_count": nc,
                "null_pct": round(nc / total * 100, 1) if total else 0
            })

        sample = df.head(5).to_string(index=True)

        result_str = f"Dataset '{alias}': {total:,} rows × {len(df.columns)} columns\n\n"
        result_str += "Schema (name | dtype | nulls%):\n"
        for s in schema:
            result_str += f"  • {s['name']} ({s['dtype']}) — {s['null_pct']}% null\n"

        # NBI-specific summary
        if "is_structurally_deficient" in df.columns:
            sd = int(df["is_structurally_deficient"].sum())
            result_str += f"\nStructurally Deficient: {sd:,} ({round(sd/total*100,1)}%)\n"
        if "state_abbr" in df.columns:
            states = df["state_abbr"].nunique()
            result_str += f"States covered: {states}\n"
        if "min_condition" in df.columns:
            avg_cond = round(df["min_condition"].mean(), 2)
            result_str += f"Avg min condition rating: {avg_cond}/9\n"

        result_str += f"\nSample rows:\n{sample}"

        data = {
            "alias": alias, "rows": total, "columns": len(df.columns),
            "column_names": df.columns.tolist(), "schema": schema, "sample_rows": sample
        }

        if include_stats:
            numeric_cols = df.select_dtypes(include=["number"]).columns
            if len(numeric_cols):
                desc = df[numeric_cols].describe().round(2)
                data["stats"] = desc.to_dict()

        return {"status": "success", "result": result_str, "data": data}


# ---------------------------------------------------------------------------
# Utilities for other modules
# ---------------------------------------------------------------------------

def get_dataset(alias: str) -> pd.DataFrame:
    if alias not in _DATASET_STORE:
        raise KeyError(f"Dataset '{alias}' not found")
    return _DATASET_STORE[alias]


def clear_datasets() -> None:
    _DATASET_STORE.clear()
