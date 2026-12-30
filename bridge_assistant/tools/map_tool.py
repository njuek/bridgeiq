"""
Map Visualization Tool — Geospatial bridge risk map using Plotly.

Renders an interactive-quality scatter map of bridges colored by risk score,
with OpenStreetMap tiles, outlier filtering, and proper Georgia bounding.
"""

import io
import base64
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from .base import BaseTool
from .dataset import _DATASET_STORE, get_dataset

logger = logging.getLogger(__name__)

# Georgia bounding box (with a small buffer)
_GA_LAT_MIN, _GA_LAT_MAX = 30.2, 35.1
_GA_LON_MIN, _GA_LON_MAX = -85.8, -80.6


class MapVisualizeTool(BaseTool):
    """
    Render a geospatial risk map of bridges.

    Produces a color-coded scatter map (green=safe → red=high-risk) plotted
    on an OpenStreetMap basemap, with bad-coordinate outliers filtered out
    and the view zoomed to the data's bounding box.
    """

    @property
    def name(self) -> str:
        return "map_bridges"

    @property
    def description(self) -> str:
        return (
            "Create a geospatial map showing bridge locations colored by risk score. "
            "Use for: 'plot a risk map', 'show bridge locations', 'map bridges by condition', "
            "'where are the high-risk bridges', 'geographic distribution of bridges', "
            "'show top N riskiest bridges on a map'. "
            "Pass n=10 to map only the top 10 highest-risk bridges. "
            "Returns a saved PNG map file."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "dataset": {
                    "type": "string",
                    "description": "Dataset alias to map (e.g. 'bridges')",
                    "default": "bridges",
                },
                "n": {
                    "type": "integer",
                    "description": (
                        "If set, map only the top N highest-risk bridges instead of all bridges. "
                        "Bridges with tied risk scores at the Nth position are all included. "
                        "Omit (or set to 0) to map all bridges."
                    ),
                    "default": 0,
                },
                "color_by": {
                    "type": "string",
                    "description": "Column to color points by: 'RISK_SCORE' (default), 'DECK_COND_058', 'SUPERSTRUCTURE_COND_059', 'SUBSTRUCTURE_COND_060'",
                    "default": "RISK_SCORE",
                },
                "title": {
                    "type": "string",
                    "description": "Custom map title (optional)",
                    "default": "",
                },
            },
            "required": ["dataset"],
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        import plotly.express as px
        import plotly.io as pio
        import pandas as pd

        dataset_alias = kwargs.get("dataset", "bridges")
        n = int(kwargs.get("n", 0))
        color_by = kwargs.get("color_by", "RISK_SCORE")
        title = kwargs.get("title", "")

        if dataset_alias not in _DATASET_STORE:
            available = list(_DATASET_STORE.keys())
            return {
                "status": "error",
                "error_message": f"Dataset '{dataset_alias}' not found. Available: {available}",
            }

        df = get_dataset(dataset_alias).copy()

        # --- Validate coordinate columns ---------------------------------
        if "LAT_016" not in df.columns or "LONG_017" not in df.columns:
            return {
                "status": "error",
                "error_message": "Dataset missing LAT_016 / LONG_017 columns. Load dataset first.",
            }

        # --- Filter out bad coordinates ----------------------------------
        df = df.dropna(subset=["LAT_016", "LONG_017"])
        df = df[
            df["LAT_016"].between(_GA_LAT_MIN, _GA_LAT_MAX) &
            df["LONG_017"].between(_GA_LON_MIN, _GA_LON_MAX)
        ]

        if df.empty:
            return {"status": "error", "error_message": "No bridges with valid coordinates after filtering."}

        # --- Ensure color column exists ----------------------------------
        if color_by not in df.columns:
            if "RISK_SCORE" in df.columns:
                color_by = "RISK_SCORE"
            else:
                return {
                    "status": "error",
                    "error_message": f"Column '{color_by}' not found. Run compute_risk_scores first.",
                }

        # --- Limit to top N by risk score (ties fully included) ---------
        if n and n > 0 and color_by in df.columns:
            df = df.sort_values(color_by, ascending=False)
            # Include all rows that tie at the Nth score
            nth_score = df[color_by].iloc[min(n, len(df)) - 1]
            df = df[df[color_by] >= nth_score].head(n + 50)  # cap runaway ties
            total_shown = len(df)
            tie_note = f" (includes ties at score {nth_score})" if total_shown > n else ""
        else:
            total_shown = len(df)
            tie_note = ""

        # --- Sort ascending so high-risk points render on top -----------
        df = df.sort_values(color_by, ascending=True)

        # --- Build hover text -------------------------------------------
        name_col = next(
            (c for c in ["27 - Feature Intersected", "7 - Facility Carried By Structure", "8 - Structure Number"]
             if c in df.columns),
            None,
        )
        county_col = next((c for c in ["3 - County Code", "COUNTY_CODE_003"] if c in df.columns), None)

        hover_parts = []
        if name_col:
            hover_parts.append(name_col)
        if county_col:
            hover_parts.append(county_col)
        if "YEAR_BUILT_027" in df.columns:
            hover_parts.append("YEAR_BUILT_027")
        if "ADT_029" in df.columns:
            hover_parts.append("ADT_029")
        if color_by not in hover_parts:
            hover_parts.append(color_by)

        # --- Color scale and labels ------------------------------------
        if color_by == "RISK_SCORE":
            color_label = "Risk Score (0–100)"
            # Plasma: deep purple (low) → magenta → bright yellow (high)
            # Fully saturated at all levels — no washed-out near-white colors
            color_scale = "Plasma"
            range_color = [0, 100]
            if title:
                map_title = title
            elif n and n > 0:
                map_title = f"Top {n} Highest-Risk Bridges — Georgia{tie_note}"
            else:
                map_title = "Bridge Risk Map — Georgia"
        else:
            color_label = color_by.replace("_", " ").title()
            color_scale = "RdYlGn"      # green=good condition, red=poor
            range_color = [0, 9]
            map_title = title or f"Bridge Condition Map ({color_label}) — Georgia"

        # --- Build figure -----------------------------------------------
        fig = px.scatter_map(
            df,
            lat="LAT_016",
            lon="LONG_017",
            color=color_by,
            color_continuous_scale=color_scale,
            range_color=range_color,
            hover_data=hover_parts,
            zoom=6,
            title=map_title,
            labels={color_by: color_label},
            opacity=0.8,
        )

        fig.update_traces(marker_size=6)

        fig.update_layout(
            map_style="carto-darkmatter",
            coloraxis_colorbar=dict(
                title=color_label,
                thickness=14,
                len=0.7,
                tickfont=dict(color="white"),
            ),
            margin=dict(l=0, r=0, t=40, b=0),
            width=1000,
            height=700,
            title_font_size=16,
            title_font_color="white",
            paper_bgcolor="#1a1a2e",
        )

        # --- Save as PNG ------------------------------------------------
        try:
            filepath = self._save_figure(fig)
        except Exception as e:
            return {"status": "error", "error_message": f"Failed to save map: {str(e)}"}

        try:
            img_b64 = self._figure_to_base64(fig)
        except Exception as e:
            return {"status": "error", "error_message": f"Failed to encode map: {str(e)}"}

        return {
            "status": "success",
            "result": (
                f"Created map: '{map_title}'\n"
                f"Bridges plotted: {total_shown:,}{tie_note}\n"
                f"Saved to: {filepath}"
            ),
            "data": {
                "image_base64": img_b64,
                "filepath": filepath,
                "chart_type": "map",
                "bridge_count": total_shown,
            },
        }

    def _figure_to_base64(self, fig) -> str:
        import plotly.io as pio
        buf = fig.to_image(format="png", scale=1.5)
        return base64.b64encode(buf).decode("utf-8")

    def _save_figure(self, fig) -> str:
        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = output_dir / f"map_{ts}.png"
        fig.write_image(str(filepath), scale=1.5)
        return str(filepath.absolute())
