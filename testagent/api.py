"""OpenAI API configuration and safe interactive onboarding."""

from __future__ import annotations

import getpass
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, TextIO


DEFAULT_OPENAI_MODEL = "gpt-5.6-luna"
TESTAGENT_PACKAGE_ROOT = Path(__file__).resolve().parent


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE .env files without adding a runtime dependency."""

    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file(TESTAGENT_PACKAGE_ROOT / ".env")


@dataclass(frozen=True, repr=False)
class APISettings:
    """Credentials stay in memory and are never persisted in run artifacts."""

    api_key: str
    model: str = DEFAULT_OPENAI_MODEL
    base_url: str | None = None

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        model: str | None = None,
        base_url: str | None = None,
    ) -> "APISettings | None":
        values = os.environ if environ is None else environ
        api_key = (
            values.get("OPENAI_API_KEY", "") or values.get("LLM_API_KEY", "")
        ).strip()
        if not api_key:
            return None
        selected_model = (
            model
            or values.get("OPENAI_MODEL")
            or values.get("LLM_MODEL_ID")
            or DEFAULT_OPENAI_MODEL
        ).strip() or DEFAULT_OPENAI_MODEL
        return cls(
            api_key=api_key,
            model=selected_model,
            base_url=(
                base_url
                or values.get("OPENAI_BASE_URL")
                or values.get("LLM_BASE_URL")
                or ""
            ).strip() or None,
        )

    def client(self):
        try:
            from openai import OpenAI
        except ImportError as error:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "缺少 openai SDK；请在 TestAgent 目录执行 pip install -e ."
            ) from error
        options: dict[str, str] = {"api_key": self.api_key}
        if self.base_url:
            options["base_url"] = self.base_url
        return OpenAI(**options)

    def public_summary(self) -> str:
        endpoint = self.base_url or "OpenAI 官方端点"
        return f"model={self.model}, endpoint={endpoint}, key=已设置（不显示）"


def configuration_guide(model: str = DEFAULT_OPENAI_MODEL) -> str:
    return f"""未检测到 OPENAI_API_KEY 或 LLM_API_KEY。TestAgent 的对话入口需要一个兼容 OpenAI API 的模型服务。

推荐在当前终端配置（Key 不会写入项目）：
  export OPENAI_API_KEY='你的 API Key'
  export OPENAI_MODEL='{model}'

如果使用兼容端点，再设置：
  export OPENAI_BASE_URL='https://你的服务地址/v1'

也支持学习版变量名：
  export LLM_API_KEY='你的 API Key'
  export LLM_BASE_URL='https://你的服务地址'
  export LLM_MODEL_ID='模型名'

然后重新运行：
  "$VENV_DIR/bin/python" -m testagent

也可以在下面临时粘贴 Key；输入不会回显，且只在本次进程内有效。"""


def interactive_api_settings(
    *,
    model: str | None = None,
    base_url: str | None = None,
    environ: Mapping[str, str] | None = None,
    input_stream: TextIO | None = None,
    output: TextIO | None = None,
    secret_fn: Callable[[str], str] | None = None,
) -> APISettings | None:
    """Resolve API settings, guiding an interactive user when the key is absent."""

    output = output or sys.stdout
    input_stream = input_stream or sys.stdin
    values = os.environ if environ is None else environ
    settings = APISettings.from_env(environ, model=model, base_url=base_url)
    if settings:
        print(f"API 配置已检测：{settings.public_summary()}", file=output)
        return settings

    selected_model = (
        model
        or values.get("OPENAI_MODEL")
        or values.get("LLM_MODEL_ID")
        or DEFAULT_OPENAI_MODEL
    ).strip() or DEFAULT_OPENAI_MODEL
    print(configuration_guide(selected_model), file=output)
    if not input_stream.isatty():
        return None

    print("", file=output)
    print("现在临时输入 API Key？[Y/n] ", end="", flush=True, file=output)
    answer = input_stream.readline().strip().lower()
    if answer not in {"", "y", "yes", "是"}:
        return None
    read_secret = secret_fn or getpass.getpass
    api_key = read_secret("API Key: ").strip()
    if not api_key:
        print("未输入 Key，已退出；配置环境变量后可重新运行。", file=output)
        return None
    return APISettings(
        api_key=api_key,
        model=selected_model,
        base_url=(
            base_url
            or values.get("OPENAI_BASE_URL")
            or values.get("LLM_BASE_URL")
            or ""
        ).strip() or None,
    )


def api_error_hint(error: Exception, settings: APISettings) -> str:
    """Return actionable diagnostics without ever echoing credentials."""

    name = type(error).__name__
    detail = str(error).strip()
    if settings.api_key:
        detail = detail.replace(settings.api_key, "<redacted>")
    if len(detail) > 500:
        detail = detail[:500] + "..."
    return (
        f"API 调用失败（{name}）：{detail or '无详细信息'}\n"
        "请检查 OPENAI_API_KEY/LLM_API_KEY、OPENAI_MODEL/LLM_MODEL_ID "
        "和 OPENAI_BASE_URL/LLM_BASE_URL；兼容端点会自动回退到 Chat Completions JSON。"
    )
