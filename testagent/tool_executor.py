"""Generic local ToolRegistry and ToolExecutor for TestAgent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


ToolHandler = Callable[[dict[str, Any]], "ToolResult"]


@dataclass(frozen=True)
class ToolSpec:
    """A tool description exposed to the LLM and guarded locally."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler = field(repr=False)

    def public_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


@dataclass(frozen=True)
class ToolResult:
    """Result returned by a local tool call."""

    observation: str
    data: Any | None = None


class ToolExecutionError(RuntimeError):
    """Raised when the LLM selects an unknown or invalid tool call."""


class ToolExecutor:
    """Validate tool names, pass arguments to handlers, and return observations."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool: {spec.name}")
        self._tools[spec.name] = spec

    def list(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def catalog(self) -> list[dict[str, Any]]:
        return [tool.public_schema() for tool in self.list()]

    def require(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as error:
            choices = ", ".join(sorted(self._tools))
            raise ToolExecutionError(f"未知工具：{name}；可选工具：{choices}") from error

    def execute(self, name: str, arguments: dict[str, Any] | None) -> ToolResult:
        tool = self.require(name)
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ToolExecutionError(f"{name} 的 arguments 必须是 JSON object")
        self._validate_required_arguments(tool, arguments)
        try:
            return tool.handler(arguments)
        except ToolExecutionError:
            raise
        except Exception as error:
            raise ToolExecutionError(f"{name} 执行失败：{error}") from error

    @staticmethod
    def _validate_required_arguments(
        tool: ToolSpec,
        arguments: dict[str, Any],
    ) -> None:
        required = tool.parameters.get("required", [])
        if not required:
            return
        missing = [
            key
            for key in required
            if key not in arguments or arguments[key] in (None, "", [])
        ]
        if missing:
            raise ToolExecutionError(
                f"{tool.name} 缺少必填参数：{', '.join(missing)}"
            )
