"""
Analytics Tools — Analysis and Visualization

Provides two tools:
  AnalyzeTool    — generates and executes pandas code to answer analytical questions
  VisualizeTool  — generates and executes matplotlib/seaborn code to create charts

These are adapted from the build-fellowship analytics assistant but with
bridge/infrastructure context baked into the prompts.
"""

import io
import logging
import time
import base64
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .base import BaseTool
from .dataset import _DATASET_STORE, get_dataset
from ..executor import SafeCodeExecutor
from ..prompts import (
    build_code_generation_prompt,
    build_visualization_prompt,
    build_error_retry_prompt,
    extract_code_from_response,
    format_dataset_schemas,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AnalyzeTool
# ---------------------------------------------------------------------------

class AnalyzeTool(BaseTool):
    """
    Execute a natural-language data analysis query by generating and running pandas code.

    Useful for: aggregations, comparisons, rankings, distributions, correlations,
    degradation trends, traffic-risk tradeoffs, state-level breakdowns, etc.
    """

    def __init__(self, llm_client, executor: SafeCodeExecutor):
        self.llm_client = llm_client
        self.executor = executor

    @property
    def name(self) -> str:
        return "analyze"

    @property
    def description(self) -> str:
        return (
            "Answer an analytical question about the bridge data by generating and "
            "executing pandas code. Use for: aggregations ('count bridges by state'), "
            "rankings ('top 10 states by deficient bridges'), distributions ('average "
            "condition by material'), correlations ('traffic vs condition'), "
            "time trends ('condition change over age'), etc."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description of the analysis to perform"
                },
                "datasets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of dataset aliases to use (e.g. ['bridges'])"
                }
            },
            "required": ["query", "datasets"]
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        query = kwargs.get("query")
        dataset_aliases = kwargs.get("datasets", [])

        if not query:
            return {"status": "error", "error_message": "query is required"}
        if not dataset_aliases:
            return {"status": "error", "error_message": "datasets list is required"}

        missing = [a for a in dataset_aliases if a not in _DATASET_STORE]
        if missing:
            return {
                "status": "error",
                "error_message": f"Datasets not found: {missing}. Available: {list(_DATASET_STORE.keys())}"
            }

        datasets = {a: get_dataset(a) for a in dataset_aliases}
        prompt = build_code_generation_prompt(query, datasets)
        start = time.time()

        try:
            code_response = self._call_llm(prompt)
            generated_code = extract_code_from_response(code_response)

            if not generated_code:
                return {"status": "error", "error_message": "LLM did not generate valid code"}

            self.executor.update_datasets(datasets)
            success, output, result = self.executor.execute(generated_code)
            elapsed = int((time.time() - start) * 1000)

            if success:
                formatted = output if output else (str(result) if result is not None else "No output")
                if len(formatted) > 1500:
                    formatted = formatted[:1500] + "\n... (truncated)"
                return {
                    "status": "success",
                    "query": query,
                    "generated_code": generated_code,
                    "result": formatted,
                    "execution_time_ms": elapsed,
                    "retry_attempted": False,
                }

            # Retry on failure
            retry_prompt = build_error_retry_prompt(query, generated_code, output)
            retry_response = self._call_llm(retry_prompt)
            retry_code = extract_code_from_response(retry_response)

            if not retry_code:
                return {
                    "status": "error",
                    "error_message": f"Initial failed: {output}. Retry also produced no code.",
                    "generated_code": generated_code,
                    "retry_attempted": True,
                }

            success2, output2, result2 = self.executor.execute(retry_code)
            elapsed = int((time.time() - start) * 1000)

            if success2:
                formatted = output2 if output2 else (str(result2) if result2 is not None else "No output")
                if len(formatted) > 1500:
                    formatted = formatted[:1500] + "\n... (truncated)"
                return {
                    "status": "success",
                    "query": query,
                    "generated_code": retry_code,
                    "result": formatted,
                    "execution_time_ms": elapsed,
                    "retry_attempted": True,
                }

            return {
                "status": "error",
                "error_message": f"Initial: {output}. Retry: {output2}",
                "generated_code": retry_code,
                "retry_attempted": True,
            }

        except Exception as e:
            return {"status": "error", "error_message": f"Unexpected error: {str(e)}", "retry_attempted": False}

    def _call_llm(self, prompt: str) -> str:
        if hasattr(self.llm_client, "chat"):
            response = self.llm_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a Python pandas expert specializing in infrastructure and bridge data analysis."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
            )
            return response.choices[0].message.content
        elif hasattr(self.llm_client, "messages"):
            response = self.llm_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=2000,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        raise RuntimeError("Unsupported LLM client")


# ---------------------------------------------------------------------------
# VisualizeTool
# ---------------------------------------------------------------------------

class VisualizeTool(BaseTool):
    """
    Create a chart from bridge data by generating and executing matplotlib/seaborn code.
    Returns a saved PNG file and base64-encoded image.
    """

    def __init__(self, llm_client, executor: SafeCodeExecutor):
        self.llm_client = llm_client
        self.executor = executor

    @property
    def name(self) -> str:
        return "visualize"

    @property
    def description(self) -> str:
        return (
            "Create a data visualization (chart/map/plot) from bridge data. "
            "Use for: risk heatmaps, condition distributions, state comparisons, "
            "aging trend lines, traffic-condition scatter plots, material breakdowns, "
            "deficient bridge counts, etc. Returns a saved chart file."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description of the desired visualization"
                },
                "datasets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of dataset aliases to use"
                },
                "chart_type": {
                    "type": "string",
                    "description": "Chart type hint: 'auto', 'bar', 'line', 'scatter', 'histogram', 'box', 'pie'",
                    "default": "auto"
                }
            },
            "required": ["query", "datasets"]
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        query = kwargs.get("query")
        dataset_aliases = kwargs.get("datasets", [])
        chart_type = kwargs.get("chart_type", "auto")

        if not query:
            return {"status": "error", "error_message": "query is required"}
        if not dataset_aliases:
            return {"status": "error", "error_message": "datasets list is required"}

        missing = [a for a in dataset_aliases if a not in _DATASET_STORE]
        if missing:
            return {
                "status": "error",
                "error_message": f"Datasets not found: {missing}. Available: {list(_DATASET_STORE.keys())}"
            }

        datasets = {a: get_dataset(a) for a in dataset_aliases}
        prompt = build_visualization_prompt(query, datasets, chart_type)
        start = time.time()

        try:
            code_response = self._call_llm(prompt)
            generated_code = extract_code_from_response(code_response)

            if not generated_code:
                return {"status": "error", "error_message": "LLM did not generate valid visualization code"}

            self.executor.update_datasets(datasets)
            success, output, _ = self.executor.execute(generated_code)
            elapsed = int((time.time() - start) * 1000)

            if not success:
                retry_prompt = build_error_retry_prompt(query, generated_code, output)
                retry_response = self._call_llm(retry_prompt)
                retry_code = extract_code_from_response(retry_response)

                if not retry_code:
                    plt.close("all")
                    return {"status": "error", "error_message": f"Failed: {output}. Retry produced no code."}

                success, output, _ = self.executor.execute(retry_code)
                elapsed = int((time.time() - start) * 1000)
                generated_code = retry_code
                retry_attempted = True
            else:
                retry_attempted = False

            if not success:
                plt.close("all")
                return {"status": "error", "error_message": f"Visualization failed after retry: {output}"}

            fig = self.executor.namespace.get("fig")
            if fig is None:
                plt.close("all")
                return {
                    "status": "error",
                    "error_message": "No figure found. Visualization code must store figure in variable 'fig'."
                }

            detected_type = chart_type if chart_type != "auto" else self._detect_chart_type(generated_code)

            try:
                filepath = self._save_figure(fig, detected_type)
            except Exception as e:
                plt.close("all")
                return {"status": "error", "error_message": f"Failed to save figure: {str(e)}"}

            try:
                img_b64 = self._figure_to_base64(fig)
            except Exception as e:
                return {"status": "error", "error_message": f"Failed to encode figure: {str(e)}"}
            finally:
                plt.close("all")

            result_msg = (
                f"Created {detected_type} chart for: '{query}'\n"
                f"Saved to: {filepath}\n"
                f"Execution time: {elapsed}ms"
                + (" (recovered from error)" if retry_attempted else "")
            )

            return {
                "status": "success",
                "result": result_msg,
                "data": {
                    "query": query,
                    "generated_code": generated_code,
                    "image_base64": img_b64,
                    "filepath": filepath,
                    "chart_type": detected_type,
                    "execution_time_ms": elapsed,
                    "retry_attempted": retry_attempted,
                }
            }

        except Exception as e:
            plt.close("all")
            return {"status": "error", "error_message": f"Unexpected error: {str(e)}"}

    def _call_llm(self, prompt: str) -> str:
        if hasattr(self.llm_client, "chat"):
            response = self.llm_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a Python data visualization expert specializing in infrastructure analysis using matplotlib and seaborn."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
            )
            return response.choices[0].message.content
        elif hasattr(self.llm_client, "messages"):
            response = self.llm_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=2000,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        raise RuntimeError("Unsupported LLM client")

    def _figure_to_base64(self, fig) -> str:
        buf = io.BytesIO()
        try:
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
            buf.seek(0)
            return base64.b64encode(buf.read()).decode("utf-8")
        finally:
            buf.close()

    def _save_figure(self, fig, chart_type: str = "chart") -> str:
        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = output_dir / f"{chart_type}_{ts}.png"
        fig.savefig(filepath, format="png", bbox_inches="tight", dpi=100)
        return str(filepath.absolute())

    def _detect_chart_type(self, code: str) -> str:
        c = code.lower()
        if "scatter" in c:
            return "scatter"
        if "hist" in c:
            return "histogram"
        if "box" in c:
            return "box"
        if "pie" in c:
            return "pie"
        if "barh" in c or "kind='barh'" in c:
            return "horizontal_bar"
        if "bar" in c or "kind='bar'" in c:
            return "bar"
        if "heatmap" in c:
            return "heatmap"
        if "plot" in c or "line" in c:
            return "line"
        return "chart"
