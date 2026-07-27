"""Terminal input helpers with line editing and history."""

from __future__ import annotations

import sys
from shutil import get_terminal_size
from typing import Callable


def create_terminal_input() -> Callable[[str], str]:
    """Return the best available terminal input function.

    In an interactive terminal, prompt_toolkit provides a small input box with
    cursor movement, deletion, and command history. In tests, pipes, or minimal
    environments, this safely falls back to Python input() with readline loaded.
    """

    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            return _prompt_toolkit_input()
        except ImportError:
            pass
    return _readline_input


def _prompt_toolkit_input() -> Callable[[str], str]:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.formatted_text import ANSI
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.styles import Style

    session = PromptSession(history=InMemoryHistory())
    style = Style.from_dict({
        "box": "ansicyan",
        "prompt": "bold ansicyan",
    })

    def read(prompt: str) -> str:
        label = prompt.strip() or "输入"
        is_password = "api key" in label.lower()
        width = max(32, min(get_terminal_size((88, 20)).columns, 120))
        title = f" {label} "
        top = "╭" + title + "─" * max(0, width - len(title) - 2) + "╮"
        bottom = "╰" + "─" * (width - 2) + "╯"
        print(f"\x1b[36m{top}\x1b[0m")
        try:
            return session.prompt(
                ANSI("\x1b[36m│\x1b[0m "),
                multiline=False,
                is_password=is_password,
                style=style,
            )
        finally:
            print(f"\x1b[36m{bottom}\x1b[0m")

    return read


def _readline_input(prompt: str) -> str:
    try:
        import readline  # noqa: F401
    except ImportError:
        pass
    label = prompt.strip() or "输入"
    width = max(32, min(get_terminal_size((88, 20)).columns, 120))
    title = f" {label} "
    print("╭" + title + "─" * max(0, width - len(title) - 2) + "╮")
    try:
        return input("│ ")
    finally:
        print("╰" + "─" * (width - 2) + "╯")
