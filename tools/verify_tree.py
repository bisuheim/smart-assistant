# -*- coding: utf-8 -*-
"""
tools/verify_tree.py
- يفحص ملفات المشروع عن:
  * محارف غير ASCII
  * أوامر شِل داخل .py (rm, cat <<'EOF', etc.)
  * تبويبات \t
  * أسطر غير مغلقة (تنصيص)
  * أول سطر ترميز
- يجرب استيراد الحزم الأساسية وتشغيل نداءات صغيرة.
"""

import sys, ast, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

SUSPECT_SHELL = re.compile(r"\b(rm -f|sudo |cat >|<<'|</|>/|;|&&|\|\|)\b")
CODING_MARK = "# -*- coding: utf-8 -*-"


def list_py(root: Path):
    for p in root.rglob("*.py"):
        # استثنِ مجلد البيئة أو build
        if any(s in p.as_posix() for s in ("/.venv", "/venv", "/build/", "/dist/")):
            continue
        yield p


def check_ascii_text(p: Path, text: str):
    # يمنع محارف غير ASCII (عدا العربية داخل النص—مسموح، المهم ما تكون محارف تحكم غريبة)
    bad = [c for c in text if (ord(c) < 9 or (13 < ord(c) < 32))]
    return bad


def main():
    print(f"[verify] root={ROOT}")
    problems = 0
    for p in list_py(ROOT):
        t = p.read_text(encoding="utf-8", errors="replace")
        # 1) أول سطر ترميز
        if not t.lstrip().startswith(CODING_MARK):
            print(
                f"[warn] {p}: missing coding mark -> add `{CODING_MARK}` as first line."
            )
        # 2) محارف تحكم غريبة
        bad = check_ascii_text(p, t)
        if bad:
            problems += 1
            print(f"[err] {p}: control characters found (count={len(bad)})")
        # 3) تبويبات
        if "\t" in t:
            problems += 1
            print(f"[err] {p}: contains TABs, replace with spaces")
        # 4) أنماط أوامر شِل
        if SUSPECT_SHELL.search(t):
            problems += 1
            print(
                f"[err] {p}: seems to contain shell snippet. Remove shell commands from .py files"
            )
        # 5) تنصيص غير مكتمل: نحاول parse
        try:
            ast.parse(t)
        except SyntaxError as e:
            problems += 1
            print(f"[err] {p}: SyntaxError -> {e}")
    # smoke import
    try:
        sys.path.insert(0, str(ROOT))
        import src.ai_kernel as _k  # noqa
        import src.web as _w  # noqa
        import src.assistant as _a  # noqa

        print("[ok] imports: ai_kernel, web, assistant")
    except Exception as e:
        problems += 1
        print(f"[err] import failed: {e}")

    print(f"[verify] problems={problems}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
