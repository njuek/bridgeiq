"""
Safe Code Execution Engine — Windows Compatible

Sandboxed Python execution for bridge data analysis.
Uses RestrictedPython for AST-level security and threading for timeout
(replaces SIGALRM which is not available on Windows).
"""

import ast
import io
import logging
import threading
from contextlib import contextmanager, redirect_stdout
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from RestrictedPython import compile_restricted_exec
from RestrictedPython.Eval import default_guarded_getiter
from RestrictedPython.Guards import (
    guarded_iter_unpack_sequence,
    guarded_unpack_sequence,
    safe_builtins,
)
from RestrictedPython.PrintCollector import PrintCollector

logger = logging.getLogger(__name__)


class TimeoutException(Exception):
    pass


class SafeCodeExecutor:
    """
    Secure code executor for bridge/infrastructure data analysis.

    Security controls:
    - AST validation blocks dangerous operations and imports
    - RestrictedPython sandboxes attribute/item access
    - Threading-based timeout (Windows-compatible)
    - Whitelisted namespace: pd, np, plt, sns + loaded DataFrames
    """

    BLOCKED_OPERATIONS = {
        "open", "file", "input", "raw_input", "execfile",
        "compile", "reload", "__import__", "eval", "exec",
        "system", "popen", "spawn", "subprocess",
    }

    BLOCKED_MODULES = {
        "os", "sys", "subprocess", "socket", "urllib", "requests",
        "http", "ftplib", "smtplib", "telnetlib", "pickle",
        "shelve", "dbm", "importlib", "builtins", "__builtin__",
    }

    BLOCKED_ATTRIBUTES = {
        "__code__", "__globals__", "__builtins__", "__loader__",
        "__spec__", "__package__", "__file__", "__name__",
        "__dict__", "__class__", "__bases__", "__subclasses__",
    }

    def __init__(self, datasets: dict, timeout_seconds: int = 30):
        """
        Args:
            datasets: Dict mapping alias → pd.DataFrame
            timeout_seconds: Max execution time (default 30s for large NBI queries)
        """
        self.datasets = datasets
        self.timeout_seconds = timeout_seconds
        self.namespace = self._create_safe_namespace()

    def execute(self, code: str) -> tuple:
        """
        Execute code safely.

        Returns:
            (success: bool, output: str, result: Any)
        """
        is_valid, error_msg = self._validate_code(code)
        if not is_valid:
            return False, f"Security Error: {error_msg}", None

        try:
            byte_code = compile_restricted_exec(code, filename="<bridge_analysis>")
            if byte_code.errors:
                return False, f"Compilation Error: {'; '.join(byte_code.errors)}", None
        except SyntaxError as e:
            return False, f"Syntax Error: {str(e)}", None

        self.namespace.pop("_print", None)
        self.namespace["_print_"] = PrintCollector

        result_container = {"success": False, "output": "", "result": None, "error": None}

        def run():
            try:
                stdout_buf = io.StringIO()
                with redirect_stdout(stdout_buf):
                    exec(byte_code.code, self.namespace)
                print_collector = self.namespace.get("_print")
                captured = print_collector() if print_collector else ""
                stdout_output = stdout_buf.getvalue()
                combined_output = (captured + "\n" + stdout_output).strip()
                result = self.namespace.get("result")
                if result is not None and not combined_output:
                    combined_output = self._format_result(result)
                elif result is not None and combined_output:
                    combined_output = combined_output + "\n\nResult:\n" + self._format_result(result)
                result_container["success"] = True
                result_container["output"] = combined_output
                result_container["result"] = result
            except Exception as e:
                result_container["error"] = f"{type(e).__name__}: {str(e)}"

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout=self.timeout_seconds)

        if thread.is_alive():
            return False, f"Execution timed out (>{self.timeout_seconds}s). Try a smaller sample.", None

        if result_container["error"]:
            return False, f"Runtime Error: {result_container['error']}", None

        return True, result_container["output"].strip(), result_container["result"]

    def update_datasets(self, datasets: dict) -> None:
        self.datasets = datasets
        for alias, df in datasets.items():
            self.namespace[alias] = df

    def _create_safe_namespace(self) -> dict:
        namespace = {
            "__builtins__": self._get_safe_builtins(),
            "_getattr_": self._safe_getattr,
            "_getitem_": self._safe_getitem,
            "_write_": self._safe_write,
            "_getiter_": default_guarded_getiter,
            "_unpack_sequence_": guarded_unpack_sequence,
            "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
        }
        namespace.update({"pd": pd, "np": np, "plt": plt, "sns": sns})
        namespace.update(self.datasets)
        return namespace

    def _get_safe_builtins(self) -> dict:
        safe = safe_builtins.copy()
        for blocked in self.BLOCKED_OPERATIONS:
            safe.pop(blocked, None)
        return safe

    def _validate_code(self, code: str) -> tuple:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Syntax error: {str(e)}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in self.BLOCKED_OPERATIONS:
                    return False, f"Blocked operation: {node.func.id}"

            if isinstance(node, (ast.Import, ast.ImportFrom)):
                module_name = None
                if isinstance(node, ast.Import):
                    module_name = node.names[0].name
                elif isinstance(node, ast.ImportFrom):
                    module_name = node.module
                if module_name and module_name.split(".")[0] in self.BLOCKED_MODULES:
                    return False, f"Blocked module: {module_name}"

            if isinstance(node, ast.Attribute):
                if node.attr in self.BLOCKED_ATTRIBUTES:
                    return False, f"Blocked attribute: {node.attr}"

        return True, ""

    def _format_result(self, result: Any) -> str:
        if isinstance(result, pd.DataFrame):
            return result.to_string(max_rows=25)
        if isinstance(result, pd.Series):
            return result.to_string(max_rows=25)
        if isinstance(result, np.ndarray):
            return str(result)
        return str(result)

    def _safe_getattr(self, obj, attr, default=None):
        if attr in self.BLOCKED_ATTRIBUTES:
            raise AttributeError(f"Access to '{attr}' is not allowed")
        return getattr(obj, attr, default)

    def _safe_getitem(self, obj, index):
        return obj[index]

    def _safe_write(self, obj):
        return obj
