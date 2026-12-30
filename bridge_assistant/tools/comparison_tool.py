"""
Year-over-Year Comparison Tool

Joins two loaded NBI datasets on structure number and computes
condition changes per bridge. Identifies bridges that degraded,
improved, or stayed stable between the two snapshots.
"""

import base64
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from .base import BaseTool
from .dataset import _DATASET_STORE, get_dataset

logger = logging.getLogger(__name__)

_CONDITION_COLS = ["DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060"]
_STRUCTURE_NUM_CANDIDATES = ["8 - Structure Number", "STRUCTURE_NUMBER_008", "structure_number"]


def _find_structure_col(df: pd.DataFrame) -> str | None:
    for c in _STRUCTURE_NUM_CANDIDATES:
        if c in df.columns:
            return c
    return None


class CompareYearsTool(BaseTool):
    """
    Compare bridge conditions between two NBI dataset snapshots (e.g. 2022 vs 2023).

    Joins on structure number, computes per-bridge condition deltas, and
    returns a summary of degraded/improved/stable bridges plus charts.
    """

    @property
    def name(self) -> str:
        return "compare_years"

    @property
    def description(self) -> str:
        return (
            "Compare bridge conditions between two loaded NBI datasets from different years. "
            "Use for: 'compare 2022 and 2023 bridge conditions', 'which bridges degraded', "
            "'year-over-year condition changes', 'how many bridges got worse'. "
            "Both datasets must be loaded first with load_nbi. "
            "Returns counts of degraded/improved/stable bridges and top deteriorating bridges."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "dataset_a": {
                    "type": "string",
                    "description": "Alias of the earlier (baseline) dataset, e.g. 'bridges_2022'",
                },
                "dataset_b": {
                    "type": "string",
                    "description": "Alias of the later dataset, e.g. 'bridges_2023'",
                },
                "label_a": {
                    "type": "string",
                    "description": "Human-readable label for dataset_a (e.g. '2022')",
                    "default": "",
                },
                "label_b": {
                    "type": "string",
                    "description": "Human-readable label for dataset_b (e.g. '2023')",
                    "default": "",
                },
            },
            "required": ["dataset_a", "dataset_b"],
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        alias_a = kwargs.get("dataset_a", "")
        alias_b = kwargs.get("dataset_b", "")
        label_a = kwargs.get("label_a", "") or alias_a
        label_b = kwargs.get("label_b", "") or alias_b

        # --- Validate datasets ------------------------------------------
        for alias in (alias_a, alias_b):
            if alias not in _DATASET_STORE:
                return {
                    "status": "error",
                    "error_message": f"Dataset '{alias}' not found. Available: {list(_DATASET_STORE.keys())}",
                }

        df_a = get_dataset(alias_a).copy()
        df_b = get_dataset(alias_b).copy()

        # --- Find structure number join key ----------------------------
        key_a = _find_structure_col(df_a)
        key_b = _find_structure_col(df_b)

        if key_a is None or key_b is None:
            return {
                "status": "error",
                "error_message": (
                    "Could not find a structure number column to join on. "
                    f"Dataset A columns: {list(df_a.columns[:10])}..."
                ),
            }

        # --- Identify available condition columns ----------------------
        cond_cols = [c for c in _CONDITION_COLS if c in df_a.columns and c in df_b.columns]
        if not cond_cols:
            return {
                "status": "error",
                "error_message": "No condition columns (DECK/SUPERSTRUCTURE/SUBSTRUCTURE) found in both datasets.",
            }

        # --- Keep only needed columns and join -------------------------
        name_col_a = next((c for c in ["27 - Feature Intersected", "7 - Facility Carried By Structure"] if c in df_a.columns), None)

        cols_a = [key_a] + cond_cols + ([name_col_a] if name_col_a else [])
        cols_b = [key_b] + cond_cols

        # Rename condition cols with suffixes before merge
        df_a_slim = df_a[cols_a].copy().rename(columns={c: f"{c}_A" for c in cond_cols})
        df_b_slim = df_b[cols_b].copy().rename(columns={c: f"{c}_B" for c in cond_cols})

        # Coerce structure numbers to string for reliable joining
        df_a_slim[key_a] = df_a_slim[key_a].astype(str).str.strip()
        df_b_slim[key_b] = df_b_slim[key_b].astype(str).str.strip()

        merged = pd.merge(
            df_a_slim, df_b_slim,
            left_on=key_a, right_on=key_b,
            how="inner",
        )

        n_matched = len(merged)
        if n_matched == 0:
            return {
                "status": "error",
                "error_message": (
                    "No matching bridges found between the two datasets. "
                    "Verify that both files are for the same state/region."
                ),
            }

        # --- Compute deltas per condition column -----------------------
        for c in cond_cols:
            col_a = f"{c}_A"
            col_b = f"{c}_B"
            merged[col_a] = pd.to_numeric(merged[col_a], errors="coerce")
            merged[col_b] = pd.to_numeric(merged[col_b], errors="coerce")
            merged[f"{c}_DELTA"] = merged[col_b] - merged[col_a]

        delta_cols = [f"{c}_DELTA" for c in cond_cols]
        merged["MIN_DELTA"] = merged[delta_cols].min(axis=1)  # worst single component change

        # --- Categorize ------------------------------------------------
        merged["_status"] = merged["MIN_DELTA"].apply(
            lambda d: "Degraded" if d < 0 else ("Improved" if d > 0 else "Stable")
        )

        n_degraded = (merged["_status"] == "Degraded").sum()
        n_improved = (merged["_status"] == "Improved").sum()
        n_stable   = (merged["_status"] == "Stable").sum()

        # --- Top deteriorating bridges ---------------------------------
        worst = merged[merged["_status"] == "Degraded"].nsmallest(10, "MIN_DELTA")
        worst_lines = []
        for _, row in worst.iterrows():
            name = row.get(name_col_a, row[key_a]) if name_col_a else row[key_a]
            delta_str = ", ".join(
                f"{c.replace('_DELTA','').replace('_COND','').replace('_058','deck').replace('_059','super').replace('_060','sub')}: {row[f'{c}']:+.0f}"
                for c in delta_cols if pd.notna(row[c]) and row[c] != 0
            )
            worst_lines.append(f"  • {name}: {delta_str or 'unchanged'}")

        # --- Chart: stacked bar of condition changes -------------------
        try:
            filepath, img_b64 = self._make_chart(
                merged, cond_cols, label_a, label_b, n_degraded, n_improved, n_stable
            )
        except Exception as e:
            filepath, img_b64 = None, None
            logger.warning(f"Chart generation failed: {e}")

        summary = (
            f"Year-over-Year Comparison: {label_a} → {label_b}\n"
            f"Matched bridges: {n_matched:,}\n\n"
            f"  Degraded (condition dropped):  {n_degraded:,} ({100*n_degraded/n_matched:.1f}%)\n"
            f"  Improved (condition rose):     {n_improved:,} ({100*n_improved/n_matched:.1f}%)\n"
            f"  Stable   (no change):          {n_stable:,} ({100*n_stable/n_matched:.1f}%)\n"
        )
        if worst_lines:
            summary += f"\nTop deteriorating bridges ({label_a} → {label_b}):\n" + "\n".join(worst_lines)

        result = {
            "status": "success",
            "result": summary,
            "data": {
                "matched": n_matched,
                "degraded": int(n_degraded),
                "improved": int(n_improved),
                "stable": int(n_stable),
                "chart_type": "bar",
            },
        }
        if filepath:
            result["data"]["filepath"] = filepath
            result["data"]["image_base64"] = img_b64

        return result

    def _make_chart(self, merged, cond_cols, label_a, label_b, n_deg, n_imp, n_sta):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.patch.set_facecolor("#0e1117")

        # -- Left: overall status pie --
        ax = axes[0]
        ax.set_facecolor("#0e1117")
        sizes = [n_deg, n_imp, n_sta]
        labels = ["Degraded", "Improved", "Stable"]
        colors = ["#e63946", "#52b788", "#adb5bd"]
        non_zero = [(s, l, c) for s, l, c in zip(sizes, labels, colors) if s > 0]
        if non_zero:
            s, l, c = zip(*non_zero)
            wedges, texts, autotexts = ax.pie(
                s, labels=l, colors=c, autopct="%1.1f%%",
                textprops=dict(color="white"), startangle=90,
            )
            for at in autotexts:
                at.set_color("white")
        ax.set_title(f"Bridge Status\n{label_a} → {label_b}", color="white", fontsize=13)

        # -- Right: mean condition by component --
        ax2 = axes[1]
        ax2.set_facecolor("#0e1117")
        short = {"DECK_COND_058": "Deck", "SUPERSTRUCTURE_COND_059": "Superstructure", "SUBSTRUCTURE_COND_060": "Substructure"}
        bar_labels, means_a, means_b = [], [], []
        for c in cond_cols:
            bar_labels.append(short.get(c, c))
            means_a.append(pd.to_numeric(merged[f"{c}_A"], errors="coerce").mean())
            means_b.append(pd.to_numeric(merged[f"{c}_B"], errors="coerce").mean())

        x = range(len(bar_labels))
        width = 0.35
        bars_a = ax2.bar([i - width/2 for i in x], means_a, width, label=label_a, color="#457b9d")
        bars_b = ax2.bar([i + width/2 for i in x], means_b, width, label=label_b, color="#e9c46a")

        ax2.set_xticks(list(x))
        ax2.set_xticklabels(bar_labels, color="white")
        ax2.set_ylabel("Mean Condition Rating (0–9)", color="white")
        ax2.set_title("Mean Condition by Component", color="white", fontsize=13)
        ax2.tick_params(colors="white")
        ax2.spines[:].set_color("#444")
        ax2.set_facecolor("#0e1117")
        ax2.legend(facecolor="#1a1a2e", labelcolor="white")
        ax2.set_ylim(0, 9)

        for bar in bars_a:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                     f"{bar.get_height():.2f}", ha="center", va="bottom", color="white", fontsize=9)
        for bar in bars_b:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                     f"{bar.get_height():.2f}", ha="center", va="bottom", color="white", fontsize=9)

        plt.tight_layout()

        # Save
        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = output_dir / f"comparison_{ts}.png"
        fig.savefig(filepath, format="png", bbox_inches="tight", dpi=120, facecolor="#0e1117")

        import io
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=120, facecolor="#0e1117")
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode("utf-8")
        buf.close()
        plt.close("all")

        return str(filepath.absolute()), img_b64
