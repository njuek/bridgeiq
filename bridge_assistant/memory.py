"""
Conversation Memory for the Bridge Infrastructure Assistant.
Tracks ReAct turns across multi-turn conversations.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class ConversationTurn:
    query: str
    thought: str
    action: str
    action_params: Dict[str, Any]
    result: str
    timestamp: datetime = field(default_factory=datetime.now)

    def format(self) -> str:
        params_str = ", ".join(f"{k}={repr(v)}" for k, v in self.action_params.items())
        return (
            f"Query: \"{self.query}\"\n"
            f"Thought: \"{self.thought}\"\n"
            f"Action: {self.action}({params_str})\n"
            f"Result: {self.result}"
        )


class ConversationMemory:
    """Tracks conversation history for the bridge analytics agent."""

    def __init__(self):
        self.turns: List[ConversationTurn] = []

    def add_turn(
        self,
        query: str,
        thought: str,
        action: str,
        action_params: Dict[str, Any],
        result: str,
    ) -> None:
        self.turns.append(ConversationTurn(
            query=query, thought=thought, action=action,
            action_params=action_params, result=result,
        ))

    def get_recent_context(self, last_n: int = 3) -> str:
        if not self.turns:
            return "=== Conversation History ===\n\nNo previous turns."
        recent = self.turns[-last_n:]
        lines = ["=== Conversation History ===\n"]
        for i, turn in enumerate(recent, 1):
            lines.append(f"Turn {i}:")
            lines.append(turn.format())
            lines.append("")
        return "\n".join(lines)

    def clear(self) -> None:
        self.turns.clear()

    def get_turn_count(self) -> int:
        return len(self.turns)

    def get_last_turn(self) -> Optional[ConversationTurn]:
        return self.turns[-1] if self.turns else None
