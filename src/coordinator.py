# -*- coding: utf-8 -*-
"""
coordinator.py
A small Coordinator/Planner that decomposes a high-level goal into subtasks,
executes them via TaskRegistry (exposed by AIKernel), and uses a simple ReAct-like loop.
Safety:
- Never runs 'sys.run' unless explicitly allowed via opts['allow_sys'] (False by default).
- Logs every action to data/kernel.log (JSONL).
"""

from typing import Dict, Any, List, Optional, Tuple
import time
import json
from pathlib import Path

LOGPATH = Path("data/kernel.log")


def _log(entry: Dict[str, Any]) -> None:
    LOGPATH.parent.mkdir(parents=True, exist_ok=True)
    with LOGPATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


class Coordinator:
    def __init__(self, kernel):
        self.kernel = kernel
        self.tasks = kernel.tasks
        self.nlp = kernel.nlp
        self.cache = getattr(kernel, "cache", None)
        self.sys = getattr(kernel, "sys", None)

    def _decompose(self, goal: str) -> List[Tuple[str, Dict[str, Any]]]:
        g = goal.lower()
        plan: List[Tuple[str, Dict[str, Any]]] = []
        if any(
            k in g for k in ["install", "pip install", "apt-get", "تثبيت", "ثبت", "ثبّت"]
        ):
            plan.append(("web.search", {"query": goal, "top_n": 3}))
            plan.append(
                (
                    "text.summarize",
                    {"text": f"Summarize web results about: {goal}", "max_lines": 6},
                )
            )
            plan.append(("sys.run", {"cmd": f"echo [suggested] installer for: {goal}"}))
            return plan
        if any(k in g for k in ["index", "scan", "فهرس", "مسح"]):
            parts = goal.split()
            root = parts[-1] if parts else "."
            plan.append(("sem.index", {"root": root}))
            return plan
        if any(k in g for k in ["find file", "search file", "بحث ملف", "ملف "]):
            plan.append(("sem.query", {"q": goal, "top_k": 10}))
            return plan
        if (
            ("?" in goal)
            or ("؟" in goal)
            or any(k in g for k in ["ما ", "كيف", "لماذا", "متى", "who", "what", "how"])
        ):
            plan.append(("web.search", {"query": goal, "top_n": 4}))
            plan.append(
                (
                    "text.summarize",
                    {"text": f"Summarize web results about: {goal}", "max_lines": 6},
                )
            )
            return plan
        plan.append(("web.search", {"query": goal, "top_n": 4}))
        plan.append(
            (
                "text.summarize",
                {"text": f"Summarize web results about: {goal}", "max_lines": 6},
            )
        )
        return plan

    def _exec_task(
        self, task_name: str, kwargs: Dict[str, Any], opts: Dict[str, Any]
    ) -> Dict[str, Any]:
        ts = int(time.time())
        try:
            if not self.tasks.has(task_name):
                raise KeyError(f"task not found: {task_name}")
            if task_name == "sys.run":
                if self.sys is None:
                    raise PermissionError("sys bridge not available")
                if not bool(opts.get("allow_sys", False)):
                    _log({"action": "blocked_sys_run", "ts": ts, "kwargs": kwargs})
                    return {
                        "task": task_name,
                        "ok": False,
                        "result": "[blocked] sys.run not allowed",
                        "error": None,
                    }
                out = self.tasks.run("sys.run", **kwargs)
                _log(
                    {
                        "action": "sys_run",
                        "ts": ts,
                        "cmd": kwargs.get("cmd", ""),
                        "out": out,
                    }
                )
                return {"task": task_name, "ok": True, "result": out, "error": None}
            out = self.tasks.run(task_name, **kwargs)
            _log({"action": "task_run", "ts": ts, "task": task_name, "kwargs": kwargs})
            return {"task": task_name, "ok": True, "result": out, "error": None}
        except Exception as e:
            err = str(e)
            _log({"action": "task_error", "ts": ts, "task": task_name, "error": err})
            return {"task": task_name, "ok": False, "result": "", "error": err}

    def plan_and_execute(
        self, goal: str, max_steps: int = 6, opts: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        opts = opts or {}
        plan = self._decompose(goal)
        steps: List[Dict[str, Any]] = []
        for i, (name, kw) in enumerate(plan):
            if i >= max_steps:
                break
            if "top_n" in kw and "top_n" in opts:
                kw["top_n"] = opts["top_n"]
            if "trusted_only" in opts:
                kw["trusted_only"] = opts["trusted_only"]
            res = self._exec_task(name, kw, opts)
            steps.append(res)
            if (not res["ok"]) and (name == "web.search"):
                retry_kw = dict(kw)
                retry_kw["top_n"] = max(1, int(kw.get("top_n", 3)) // 2)
                retry = self._exec_task("web.search", retry_kw, opts)
                steps.append(
                    {
                        "task": "web.search.retry",
                        "ok": retry["ok"],
                        "result": retry["result"],
                        "error": retry["error"],
                    }
                )
        final = (
            steps[-1]
            if steps
            else {"ok": False, "result": "no steps executed", "error": None}
        )
        out = {"goal": goal, "steps": steps, "final": final}
        _log(
            {
                "action": "plan_complete",
                "ts": int(time.time()),
                "goal": goal,
                "steps": len(steps),
            }
        )
        return out
