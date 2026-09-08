"""``Trajectory`` / ``TrajectoryGroup`` from ART when it is installed, or small
stand-ins with the same surface when it is not.

Training needs the real thing (``pip install openpipe-art``).  Everything else
in this repo -- the environment, the rollout loop, the reward logic, the mock
policy and the tests -- only touches the handful of attributes replicated here,
so it can run on any laptop without the GPU-oriented dependency tree.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

try:  # pragma: no cover - exercised only where ART is installed
    import art as _art

    Trajectory = _art.Trajectory
    TrajectoryGroup = _art.TrajectoryGroup
    HAVE_ART = True
except ImportError:  # pragma: no cover - the common case on a laptop
    HAVE_ART = False

    def _choice_to_message(choice: Any) -> Dict[str, Any]:
        """Convert an OpenAI ``Choice`` (or look-alike) into a plain assistant message dict."""
        msg = choice.message
        out: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ]
        return out

    class Trajectory:  # type: ignore[no-redef]
        """Minimal stand-in for ``art.Trajectory``."""

        def __init__(
            self,
            messages_and_choices: Optional[List[Any]] = None,
            tools: Optional[List[Dict[str, Any]]] = None,
            reward: float = 0.0,
            metrics: Optional[Dict[str, Any]] = None,
            metadata: Optional[Dict[str, Any]] = None,
            logs: Optional[List[str]] = None,
        ) -> None:
            self.messages_and_choices: List[Any] = list(messages_and_choices or [])
            self.tools = tools
            self.reward = reward
            self.metrics: Dict[str, Any] = dict(metrics or {})
            self.metadata: Dict[str, Any] = dict(metadata or {})
            self.logs: List[str] = list(logs or [])

        def messages(self) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for item in self.messages_and_choices:
                if isinstance(item, dict):
                    m = dict(item)
                    if m.get("content") is None:
                        m["content"] = ""
                    out.append(m)
                else:
                    out.append(_choice_to_message(item))
            return out

        def log(self, message: str) -> None:
            self.logs.append(message)

        def finish(self) -> "Trajectory":
            return self

        def __repr__(self) -> str:
            return f"Trajectory(reward={self.reward}, metrics={self.metrics}, metadata={self.metadata})"

    class TrajectoryGroup:  # type: ignore[no-redef]
        """Minimal stand-in for ``art.TrajectoryGroup`` (already-awaited trajectories only)."""

        def __init__(self, trajectories: Iterable[Any] = (), exceptions: Iterable[BaseException] = ()) -> None:
            self.trajectories: List[Trajectory] = []
            self.exceptions: List[BaseException] = list(exceptions)
            for t in trajectories:
                if isinstance(t, BaseException):
                    self.exceptions.append(t)
                else:
                    self.trajectories.append(t)

        def __iter__(self):
            return iter(self.trajectories)

        def __len__(self) -> int:
            return len(self.trajectories)


__all__ = ["HAVE_ART", "Trajectory", "TrajectoryGroup"]
