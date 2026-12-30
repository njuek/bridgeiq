"""
BridgeInfrastructureAgent — ReAct Agent for NBI Bridge Analysis

Orchestrates all bridge analysis tools using the ReAct pattern:
  Think → Act → Observe → repeat until DONE

Supports:
  - Risk detection and ranking
  - Geospatial and temporal analysis
  - Condition trend analysis
  - Traffic-risk tradeoffs
  - Natural language Q&A over the NBI dataset
  - Multi-turn conversation with memory
"""

import json
import logging
from typing import Any, Dict, List

from .executor import SafeCodeExecutor
from .memory import ConversationMemory
from .prompts import build_agent_prompt
from .tools.base import BaseTool
from .tools.dataset import LoadNBITool, ListDatasetsTool, InspectDatasetTool, _DATASET_STORE
from .tools.analytics import AnalyzeTool, VisualizeTool
from .tools.risk import ComputeRiskScoresTool, TopRiskBridgesTool, FilterBridgesTool
from .tools.map_tool import MapVisualizeTool
from .tools.path_tool import PathRiskTool
from .tools.comparison_tool import CompareYearsTool

logger = logging.getLogger(__name__)


class BridgeInfrastructureAgent:
    """
    ReAct agent for bridge infrastructure risk analysis.

    Usage:
        >>> from anthropic import Anthropic
        >>> agent = BridgeInfrastructureAgent(Anthropic())
        >>> result = agent.run("Which states have the most structurally deficient bridges?")
        >>> print(result["answer"])
    """

    def __init__(
        self,
        llm_client,
        max_iterations: int = 20,
        verbose: bool = True,
    ):
        self.llm_client = llm_client
        self.max_iterations = max_iterations
        self.verbose = verbose

        self.memory = ConversationMemory()
        self.executor = SafeCodeExecutor({}, timeout_seconds=30)

        self.tools: Dict[str, BaseTool] = {
            "load_nbi": LoadNBITool(),
            "list_datasets": ListDatasetsTool(),
            "inspect_dataset": InspectDatasetTool(),
            "compute_risk_scores": ComputeRiskScoresTool(),
            "top_risk_bridges": TopRiskBridgesTool(),
            "filter_bridges": FilterBridgesTool(),
            "analyze": AnalyzeTool(llm_client, self.executor),
            "visualize": VisualizeTool(llm_client, self.executor),
            "map_bridges": MapVisualizeTool(),
            "path_risk": PathRiskTool(),
            "compare_years": CompareYearsTool(),
        }

        logger.info(f"BridgeInfrastructureAgent initialized with {len(self.tools)} tools")

    def run(self, user_query: str) -> Dict[str, Any]:
        """
        Execute the ReAct loop to answer a bridge infrastructure query.

        Returns:
            Dict with keys: status, answer, visualizations, iterations, conversation_history
        """
        iterations = 0
        visualizations = []
        conversation_history = []

        if self.verbose:
            print(f"\n{'='*80}")
            print(f"QUERY: {user_query}")
            print(f"{'='*80}")

        while iterations < self.max_iterations:
            iterations += 1

            # Build prompt
            try:
                agent_prompt = self._build_context_prompt(user_query, iterations)
            except Exception as e:
                return {"status": "error", "error_message": f"Prompt build failed: {str(e)}", "iterations": iterations}

            # Call LLM
            try:
                llm_response = self._call_llm_for_action(agent_prompt)
            except Exception as e:
                return {"status": "error", "error_message": f"LLM error: {str(e)}", "iterations": iterations}

            thought = llm_response.get("thought", "")
            action = llm_response.get("action", "")
            parameters = llm_response.get("parameters", {})

            logger.info(f"=== Iteration {iterations} === ACTION: {action}")
            self._print_step(iterations, thought, action, parameters)

            # Check for clarification request
            if action == "CLARIFY":
                question = parameters.get("question", "")
                if self.verbose:
                    print(f"\nCLARIFY: {question}")
                return {
                    "status": "clarification_needed",
                    "question": question,
                    "answer": question,
                    "visualizations": visualizations,
                    "iterations": iterations,
                    "conversation_history": conversation_history,
                }

            # Check for completion
            if action == "DONE":
                final_answer = parameters.get("answer", "")
                if not final_answer:
                    return {
                        "status": "error",
                        "error_message": "Agent used DONE without providing an answer",
                        "iterations": iterations,
                    }
                if self.verbose:
                    print(f"\n{'='*80}")
                    print(f"ANSWER:\n{final_answer}")
                    print(f"{'='*80}")
                return {
                    "status": "success",
                    "answer": final_answer,
                    "visualizations": visualizations,
                    "iterations": iterations,
                    "conversation_history": conversation_history,
                }

            # Execute tool
            result = self._execute_tool(action, parameters)
            self._print_result(result)

            # Collect visualizations (visualize, map_bridges, path_risk, compare_years)
            if action in ("visualize", "map_bridges", "path_risk", "compare_years") and result.get("status") == "success":
                data = result.get("data", {})
                if isinstance(data, dict) and "filepath" in data:
                    visualizations.append({
                        "filepath": data["filepath"],
                        "chart_type": data.get("chart_type", "chart"),
                        "query": data.get("query", parameters.get("title", parameters.get("dataset", "map"))),
                    })

            # Sync datasets into executor
            self._update_executor_datasets()

            # Store in memory
            result_summary = self._summarize_result(result)
            self.memory.add_turn(
                query=user_query,
                thought=thought,
                action=action,
                action_params=parameters,
                result=result_summary,
            )
            conversation_history.append({
                "iteration": iterations,
                "thought": thought,
                "action": action,
                "parameters": parameters,
                "result": result,
            })

        return {
            "status": "error",
            "error_message": f"Max iterations ({self.max_iterations}) reached without completing.",
            "iterations": iterations,
            "conversation_history": conversation_history,
        }

    def _build_context_prompt(self, user_query: str, current_iteration: int) -> str:
        base_prompt = build_agent_prompt(
            tools=list(self.tools.values()),
            datasets=_DATASET_STORE,
            max_iterations=self.max_iterations,
        )
        recent_context = self.memory.get_recent_context(last_n=3)
        return f"""{base_prompt}

{recent_context}

## Current Iteration: {current_iteration} / {self.max_iterations}
Budget used: {current_iteration}/{self.max_iterations}. If ≥ 15: synthesize immediately with DONE.

## Current User Query
{user_query}

Respond with valid JSON:
{{
  "thought": "your reasoning",
  "action": "tool_name or DONE",
  "parameters": {{...}}
}}
"""

    def _call_llm_for_action(self, prompt: str) -> Dict[str, Any]:
        try:
            if hasattr(self.llm_client, "chat"):  # OpenAI
                response = self.llm_client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content
            elif hasattr(self.llm_client, "messages"):  # Anthropic
                response = self.llm_client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=2000,
                    temperature=0.1,
                    messages=[{"role": "user", "content": prompt}],
                )
                content = response.content[0].text
            else:
                raise RuntimeError("Unsupported LLM client")

            # Parse JSON
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                if "```json" in content:
                    start = content.find("```json") + 7
                    end = content.find("```", start)
                    parsed = json.loads(content[start:end].strip())
                else:
                    raise RuntimeError(f"Invalid JSON response: {content[:300]}")

            if "thought" not in parsed or "action" not in parsed:
                raise RuntimeError(f"Missing required fields: {parsed}")

            if "parameters" not in parsed:
                parsed["parameters"] = {}

            # Normalize DONE answer key
            if parsed["action"] == "DONE":
                if "answer" not in parsed["parameters"]:
                    if "answer" in parsed:
                        parsed["parameters"]["answer"] = parsed["answer"]
                    elif "final_answer" in parsed.get("parameters", {}):
                        parsed["parameters"]["answer"] = parsed["parameters"]["final_answer"]

            return parsed

        except Exception as e:
            raise RuntimeError(f"LLM call failed: {str(e)}")

    def _execute_tool(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name not in self.tools:
            return {
                "status": "error",
                "error_message": f"Tool '{tool_name}' not found. Available: {list(self.tools.keys())}",
            }
        try:
            return self.tools[tool_name].execute(**parameters)
        except TypeError as e:
            return {"status": "error", "error_message": f"Invalid parameters for '{tool_name}': {str(e)}"}
        except Exception as e:
            return {"status": "error", "error_message": f"Tool error: {str(e)}"}

    def _update_executor_datasets(self) -> None:
        self.executor.update_datasets(_DATASET_STORE)

    def _summarize_result(self, result: Dict[str, Any]) -> str:
        if result.get("status") == "error":
            return f"Error: {result.get('error_message', 'Unknown')}"
        r = str(result.get("result", ""))
        return r[:500] + "... (truncated)" if len(r) > 500 else r

    def _print_step(self, iteration: int, thought: str, action: str, parameters: Dict[str, Any]) -> None:
        if not self.verbose:
            return
        print(f"\n{'='*80}")
        print(f"ITERATION {iteration}")
        print(f"THOUGHT: {thought}")
        print(f"ACTION: {action}")
        if parameters:
            for k, v in parameters.items():
                v_str = str(v)
                print(f"  {k}: {v_str[:120]}{'...' if len(v_str) > 120 else ''}")

    def _print_result(self, result: Dict[str, Any]) -> None:
        if not self.verbose:
            return
        status = result.get("status", "unknown")
        if status == "success":
            r = str(result.get("result", ""))
            print(f"\nRESULT: {r[:600]}{'...' if len(r) > 600 else ''}")
        else:
            print(f"\nERROR: {result.get('error_message', 'Unknown error')}")

    def clear_memory(self) -> None:
        self.memory.clear()

    def get_tools(self) -> Dict[str, BaseTool]:
        return self.tools
