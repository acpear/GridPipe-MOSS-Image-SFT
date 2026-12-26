"""GridPipe package entry point."""

from .engine import Engine
from .task import Task

__all__ = ["Engine", "Task"]


def main() -> None:
    """Print the run command."""
    print("Use: uv run python work.py")
