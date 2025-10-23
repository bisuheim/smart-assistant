# -*- coding: utf-8 -*-
# tasks.py - tiny task registry for AI kernel

from typing import Callable, Dict, Any, List


class TaskRegistry:
    def __init__(self):
        self._tasks: Dict[str, Callable[..., Any]] = {}

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("task name must be non-empty string")
        self._tasks[name] = fn

    def has(self, name: str) -> bool:
        return name in self._tasks

    def run(self, name: str, **kwargs) -> Any:
        if name not in self._tasks:
            raise KeyError(f"unknown task: {name}")
        return self._tasks[name](**kwargs)

    def list(self) -> List[str]:
        return sorted(self._tasks.keys())
