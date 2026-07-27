"""Small OpenAI-compatible LLM client for local TestAgent experiments.

This file intentionally keeps the same learning-friendly spelling requested by
the user: LLM_Clinet.py. The packaged TestAgent code uses the same environment
variables through testagent.api and testagent.reasoning.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from openai import OpenAI


def load_env_file(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE lines into os.environ without extra dependencies."""

    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file(Path(__file__).resolve().parent / ".env")
load_env_file()


class HelloAgentsLLM:
    """OpenAI-compatible Chat Completions client used by the Agent planner."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int | None = None,
    ):
        self.model = model or os.getenv("LLM_MODEL_ID") or os.getenv("OPENAI_MODEL")
        api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = base_url or os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        timeout = timeout or int(os.getenv("LLM_TIMEOUT", 120))
        if not all([self.model, api_key, base_url]):
            raise ValueError("缺少 LLM_MODEL_ID、LLM_API_KEY 或 LLM_BASE_URL。")
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def think(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0,
        stream: bool = False,
    ) -> str | None:
        """Call the configured model and return text."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=stream,
            )
            if not stream:
                return response.choices[0].message.content

            chunks: list[str] = []
            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content or ""
                print(content, end="", flush=True)
                chunks.append(content)
            print()
            return "".join(chunks)
        except Exception as error:
            print(f"LLM 调用失败: {error}")
            return None

    def think_json(self, messages: list[dict[str, str]], temperature: float = 0) -> dict[str, Any] | None:
        """Call the model and parse a JSON object from its response."""

        text = self.think(messages, temperature=temperature)
        if not text:
            return None
        json_text = extract_json_text(text)
        if not json_text:
            print(f"模型没有返回 JSON 对象:\n{text}")
            return None
        try:
            return json.loads(json_text)
        except json.JSONDecodeError as error:
            print(f"JSON 解析失败: {error}\n{json_text}")
            return None


def extract_json_text(text: str) -> str | None:
    """Extract a JSON object from plain text or a fenced code block."""

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    plain = re.search(r"(\{.*\})", text, re.DOTALL)
    return plain.group(1) if plain else None


if __name__ == "__main__":
    llm = HelloAgentsLLM()
    print(llm.think([
        {"role": "system", "content": "你是一个简洁的 Python 助手。"},
        {"role": "user", "content": "用一句话解释 Chat Completions API。"},
    ]))
