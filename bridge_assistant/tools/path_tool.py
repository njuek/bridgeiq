"""
Path Corridor Risk Tool

Given two Georgia locations (city names or lat/lon), finds all NBI bridges
that lie within a corridor along the direct route and categorizes them by
risk level. Returns a map and a risk summary.

This is a corridor-analysis tool, not a turn-by-turn router. It answers:
  "What bridges will I cross between Atlanta and Savannah, and how risky are they?"
"""

import base64
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseTool
from .dataset import _DATASET_STORE, get_dataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Georgia city geocoding (lat, lon)
# ---------------------------------------------------------------------------
_GA_CITIES: Dict[str, Tuple[float, float]] = {
    "atlanta":      (33.7490, -84.3880),
    "savannah":     (32.0835, -81.0998),
    "augusta":      (33.4735, -82.0105),
    "columbus":     (32.4600, -84.9877),
    "macon":        (32.8407, -83.6324),
    "athens":       (33.9519, -83.3576),
    "albany":       (31.5785, -84.1557),
    "valdosta":     (30.8327, -83.2785),
    "gainesville":  (34.2979, -83.8241),
    "dalton":       (34.7698, -84.9702),
    "rome":         (34.2570, -85.1647),
    "brunswick":    (31.1499, -81.4915),
    "warner robins":(32.6130, -83.5996),
    "roswell":      (34.0232, -84.3616),
    "sandy springs":(33.9304, -84.3733),
    "johns creek":  (34.0289, -84.1985),
    "alpharetta":   (34.0754, -84.2941),
    "marietta":     (33.9526, -84.5499),
    "smyrna":       (33.8840, -84.5144),
    "peachtree city":(33.3965,-84.5955),
    "statesboro":   (32.4488, -81.7832),
    "lagrange":     (33.0398, -85.0311),
    "newnan":       (33.3807, -84.7997),
    "douglasville": (33.7515, -84.7477),
    "canton":       (34.2368, -84.4913),
    "hinesville":   (31.8468, -81.5960),
    "stockbridge":  (33.5443, -84.2341),
    "tifton":       (31.4502, -83.5085),
    "cairo":        (30.8774, -84.2038),
    "thomasville":  (30.8366, -83.9788),
    "milledgeville":(33.0801, -83.2321),
    "carrollton":   (33.5801, -85.0766),
    "griffin":      (33.2468, -84.2641),
    "tucker":       (33.8543, -84.2168),
}

_RISK_THRESHOLDS = {"high": 60, "medium": 35}   # scores ≥ high = red, ≥ medium = orange


def _geocode(location: str) -> Optional[Tuple[float, float]]:
    """Look up Georgia city name → (lat, lon). Case-insensitive."""
    key = location.strip().lower()
    if key in _GA_CITIES:
        return _GA_CITIES[key]
    # Partial match
    for city, coords in _GA_CITIES.items():
        if key in city or city in key:
            return coords
    return None


def _point_to_segment_distance(
    px: float, py: float,
    ax: float, ay: float,
    bx: float, by: float,
) -> float:
    """
    Return the perpendicular distance (in degrees, approximate) from point P
    to line segment AB, clamped to the segment (not the infinite line).
    """
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _deg_to_km(deg: float) -> float:
    """Rough conversion: 1 degree latitude ≈ 111 km."""
    return deg * 111.0


class PathRiskTool(BaseTool):
    """
    Analyze bridge risk along a corridor between two Georgia locations.

    Finds all NBI bridges within `corridor_km` kilometers of the direct line
    between origin and destination, categorizes them by risk level, and
    produces a map showing safe (green), moderate (orange), and high-risk
    (red) bridges along the route.
    """

    @property
    def name(self) -> str:
        return "path_risk"

    @property
    def description(self) -> str:
        return (
            "Find bridges along the route between two Georgia locations and assess their risk. "
            "Use for: 'plan a route from Atlanta to Savannah avoiding risky bridges', "
            "'what bridges are on the way from Macon to Augusta', "
            "'show bridge risks on the Atlanta to Columbus route'. "
            "Returns a risk summary and a map of bridges along the corridor."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "origin": {
                    "type": "string",
                    "description": "Starting location — Georgia city name (e.g. 'Atlanta') or 'lat,lon'",
                },
                "destination": {
                    "type": "string",
                    "description": "Ending location — Georgia city name (e.g. 'Savannah') or 'lat,lon'",
                },
                "dataset": {
                    "type": "string",
                    "description": "Dataset alias to use (default: 'bridges')",
                    "default": "bridges",
                },
                "corridor_km": {
                    "type": "number",
                    "description": "Width of the route corridor in km (default: 20)",
                    "default": 20,
                },
            },
            "required": ["origin", "destination"],
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        import plotly.express as px

        origin_str = kwargs.get("origin", "")
        dest_str = kwargs.get("destination", "")
        dataset_alias = kwargs.get("dataset", "bridges")
        corridor_km = float(kwargs.get("corridor_km", 20))

        # --- Resolve locations ------------------------------------------
        origin = self._parse_location(origin_str)
        dest = self._parse_location(dest_str)

        if origin is None:
            return {"status": "error", "error_message": f"Could not find location: '{origin_str}'. Use a Georgia city name or 'lat,lon'."}
        if dest is None:
            return {"status": "error", "error_message": f"Could not find location: '{dest_str}'. Use a Georgia city name or 'lat,lon'."}

        # --- Load dataset -----------------------------------------------
        if dataset_alias not in _DATASET_STORE:
            return {"status": "error", "error_message": f"Dataset '{dataset_alias}' not loaded. Run load_nbi first."}

        df = get_dataset(dataset_alias).copy()

        if "LAT_016" not in df.columns or "LONG_017" not in df.columns:
            return {"status": "error", "error_message": "Dataset missing coordinates. Ensure dataset is loaded and preprocessed."}

        if "RISK_SCORE" not in df.columns:
            return {"status": "error", "error_message": "RISK_SCORE column not found. Run compute_risk_scores first."}

        df = df.dropna(subset=["LAT_016", "LONG_017", "RISK_SCORE"])

        # --- Find bridges in corridor -----------------------------------
        corridor_deg = corridor_km / 111.0
        ax, ay = origin[1], origin[0]   # lon, lat
        bx, by = dest[1], dest[0]

        distances = df.apply(
            lambda row: _point_to_segment_distance(
                row["LONG_017"], row["LAT_016"], ax, ay, bx, by
            ),
            axis=1,
        )
        corridor_df = df[distances <= corridor_deg].copy()

        if corridor_df.empty:
            return {
                "status": "error",
                "error_message": (
                    f"No bridges found within {corridor_km} km of the route from "
                    f"'{origin_str}' to '{dest_str}'. Try increasing corridor_km."
                ),
            }

        # --- Categorize risk --------------------------------------------
        corridor_df["_risk_category"] = corridor_df["RISK_SCORE"].apply(
            lambda s: "High Risk" if s >= _RISK_THRESHOLDS["high"]
                      else ("Moderate Risk" if s >= _RISK_THRESHOLDS["medium"]
                            else "Low Risk")
        )

        n_total  = len(corridor_df)
        n_high   = (corridor_df["_risk_category"] == "High Risk").sum()
        n_medium = (corridor_df["_risk_category"] == "Moderate Risk").sum()
        n_low    = (corridor_df["_risk_category"] == "Low Risk").sum()

        # --- Name resolution --------------------------------------------
        name_col = next(
            (c for c in ["27 - Feature Intersected", "7 - Facility Carried By Structure", "8 - Structure Number"]
             if c in corridor_df.columns),
            None,
        )

        # Top risky bridges on route
        top_risky = corridor_df.nlargest(5, "RISK_SCORE")
        risky_lines = []
        for _, row in top_risky.iterrows():
            name = row.get(name_col, "Unknown") if name_col else "Unknown"
            risky_lines.append(f"  • {name} — Risk {row['RISK_SCORE']:.1f}/100 ({row['_risk_category']})")

        # --- Build map --------------------------------------------------
        color_map = {"High Risk": "#e63946", "Moderate Risk": "#f4a261", "Low Risk": "#52b788"}
        category_order = ["Low Risk", "Moderate Risk", "High Risk"]

        hover = [c for c in [name_col, "RISK_SCORE", "_risk_category", "YEAR_BUILT_027", "ADT_029"] if c and c in corridor_df.columns]

        fig = px.scatter_map(
            corridor_df.sort_values("RISK_SCORE"),
            lat="LAT_016",
            lon="LONG_017",
            color="_risk_category",
            color_discrete_map=color_map,
            category_orders={"_risk_category": category_order},
            hover_data=hover,
            zoom=7,
            title=f"Bridge Risk: {origin_str.title()} → {dest_str.title()} ({corridor_km:.0f} km corridor)",
            opacity=0.85,
        )

        # Add route line
        fig.add_scattermap(
            lat=[origin[0], dest[0]],
            lon=[origin[1], dest[1]],
            mode="lines+markers",
            line=dict(width=3, color="#ffffff"),
            marker=dict(size=10, color="#ffffff"),
            name="Route",
            hoverinfo="skip",
        )

        fig.update_traces(marker_size=8, selector=dict(type="scattermap", mode="markers"))
        fig.update_layout(
            map_style="carto-darkmatter",
            margin=dict(l=0, r=0, t=40, b=0),
            width=1000,
            height=700,
            title_font_size=15,
            title_font_color="white",
            paper_bgcolor="#1a1a2e",
            legend=dict(font=dict(color="white"), bgcolor="rgba(0,0,0,0.4)"),
        )

        try:
            filepath = self._save_figure(fig, origin_str, dest_str)
            img_b64 = self._figure_to_base64(fig)
        except Exception as e:
            return {"status": "error", "error_message": f"Map rendering failed: {str(e)}"}

        summary = (
            f"Route: {origin_str.title()} → {dest_str.title()} ({corridor_km:.0f} km corridor)\n"
            f"Bridges found: {n_total}\n"
            f"  • High Risk  (≥60): {n_high}\n"
            f"  • Moderate   (35–59): {n_medium}\n"
            f"  • Low Risk   (<35): {n_low}\n"
            + (f"\nHighest-risk bridges on route:\n" + "\n".join(risky_lines) if risky_lines else "")
            + (f"\n\n⚠ {n_high} high-risk bridge(s) detected on this route." if n_high > 0 else "\n✓ No high-risk bridges on this route.")
        )

        return {
            "status": "success",
            "result": summary,
            "data": {
                "filepath": filepath,
                "image_base64": img_b64,
                "chart_type": "map",
                "origin": origin_str,
                "destination": dest_str,
                "bridges_in_corridor": n_total,
                "high_risk_count": int(n_high),
                "moderate_risk_count": int(n_medium),
                "low_risk_count": int(n_low),
            },
        }

    def _parse_location(self, s: str) -> Optional[Tuple[float, float]]:
        """Parse city name or 'lat,lon' string into (lat, lon)."""
        s = s.strip()
        if "," in s:
            parts = s.split(",")
            if len(parts) == 2:
                try:
                    return float(parts[0].strip()), float(parts[1].strip())
                except ValueError:
                    pass
        return _geocode(s)

    def _figure_to_base64(self, fig) -> str:
        buf = fig.to_image(format="png", scale=1.5)
        return base64.b64encode(buf).decode("utf-8")

    def _save_figure(self, fig, origin: str, dest: str) -> str:
        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = lambda s: s.lower().replace(" ", "_")[:12]
        filepath = output_dir / f"path_{safe(origin)}_to_{safe(dest)}_{ts}.png"
        fig.write_image(str(filepath), scale=1.5)
        return str(filepath.absolute())
