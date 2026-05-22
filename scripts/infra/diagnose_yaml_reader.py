#!/usr/bin/env python3
"""Diagnose the 'str' object has no attribute 'column' YAML error.

Run from the repo root inside the wheatley-csi env:

    python scripts/infra/diagnose_yaml_reader.py
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
section("1. Python + venv + PyYAML identity")
# ---------------------------------------------------------------------------
print(f"sys.version       = {sys.version!r}")
print(f"sys.executable    = {sys.executable!r}")
print(f"sys.prefix        = {sys.prefix!r}")
print(f"sys.base_prefix   = {sys.base_prefix!r}")
print(f"VIRTUAL_ENV       = {os.environ.get('VIRTUAL_ENV', '(unset)')!r}")
print(f"PYTHONDONTWRITEBYTECODE = {os.environ.get('PYTHONDONTWRITEBYTECODE', '(unset)')!r}")
print(f"PYTHONPATH        = {os.environ.get('PYTHONPATH', '(unset)')!r}")

import yaml

print(f"yaml.__file__     = {yaml.__file__!r}")
print(f"yaml.__version__  = {yaml.__version__!r}")

import yaml.reader

print(f"yaml.reader.__file__ = {yaml.reader.__file__!r}")
reader_src = Path(yaml.reader.__file__)
print(f"yaml.reader source on disk size = {reader_src.stat().st_size} bytes")
pyc = (
    reader_src.parent
    / "__pycache__"
    / f"reader.cpython-{sys.version_info[0]}{sys.version_info[1]}.pyc"
)
print(f"yaml.reader .pyc exists = {pyc.is_file()}  (path={pyc})")
if pyc.is_file():
    src_mtime = reader_src.stat().st_mtime
    pyc_mtime = pyc.stat().st_mtime
    print(f"  reader.py mtime   = {src_mtime}")
    print(f"  reader.pyc mtime  = {pyc_mtime}")
    print(f"  pyc is stale?     = {pyc_mtime < src_mtime}")

# ---------------------------------------------------------------------------
section("2. Reader.forward bytecode introspection")
# ---------------------------------------------------------------------------
# If the .pyc is stale or the module was monkey-patched, the bytecode
# of Reader.forward will differ from what reader.py on disk shows.
src_lines = reader_src.read_text(encoding="utf-8").splitlines()
forward_src_idx = next(
    (i for i, line in enumerate(src_lines, 1) if line.strip().startswith("def forward(")),
    None,
)
print(f"reader.py 'def forward' starts at source line {forward_src_idx}")
print(
    f"Reader.forward.__code__.co_filename   = {yaml.reader.Reader.forward.__code__.co_filename!r}"
)
print(
    f"Reader.forward.__code__.co_firstlineno = {yaml.reader.Reader.forward.__code__.co_firstlineno!r}"
)
print(f"Reader.forward.__module__              = {yaml.reader.Reader.forward.__module__!r}")
print(f"id(yaml.reader.Reader)                 = {id(yaml.reader.Reader)}")
print(f"id(yaml.Loader.__mro__[1])             = {id(yaml.Loader.__mro__[1])}")
print(f"yaml.SafeLoader.__mro__ = {[c.__name__ for c in yaml.SafeLoader.__mro__]}")

# Confirm forward() at line co_firstlineno matches reader.py source.
co_first = yaml.reader.Reader.forward.__code__.co_firstlineno
print(f"Source at co_firstlineno {co_first}: {src_lines[co_first - 1]!r}")

# ---------------------------------------------------------------------------
section("3. Direct safe_load on configs/attacks/null.yaml (no project imports)")
# ---------------------------------------------------------------------------
repo_root = Path(__file__).resolve().parents[2]
yaml_path = repo_root / "configs" / "attacks" / "null.yaml"
print(f"YAML target: {yaml_path}")
print(
    f"exists={yaml_path.is_file()}  size={yaml_path.stat().st_size if yaml_path.is_file() else '-'}"
)
print("--- file bytes (first 256) ---")
print(yaml_path.read_bytes()[:256])
print("--- end bytes ---")

print("\nAttempt 1: yaml.safe_load(open(...))")
try:
    with yaml_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    print(f"OK -> type={type(data).__name__} keys={list(data.keys())[:5]}")
except BaseException as exc:
    print(f"FAILED: {type(exc).__name__}: {exc}")
    # If self.column raised, dump self at fault point.
    if "column" in str(exc):
        print("\nIntrospecting failing self via re-run with sys.settrace ...")
        captured = {}

        def tracer(frame, event, arg):
            if event == "exception" and frame.f_code.co_name == "forward":
                captured["self"] = frame.f_locals.get("self")
                captured["type"] = type(frame.f_locals.get("self"))
                captured["module"] = frame.f_code.co_filename
            return tracer

        sys.settrace(tracer)
        try:
            with yaml_path.open("r", encoding="utf-8") as fh:
                yaml.safe_load(fh)
        except BaseException:
            pass
        finally:
            sys.settrace(None)
        print(f"captured self type   = {captured.get('type')}")
        print(f"captured self repr   = {captured.get('self')!r}"[:300])
        s = captured.get("self")
        if s is not None:
            print(f"  hasattr column     = {hasattr(s, 'column')}")
            print(f"  type(s).__mro__    = {[c.__name__ for c in type(s).__mro__]}")
            print(f"  isinstance Reader  = {isinstance(s, yaml.reader.Reader)}")

# ---------------------------------------------------------------------------
section("4. Repeat in a SUBPROCESS that imports nothing else")
# ---------------------------------------------------------------------------
# If this passes in a clean subprocess but fails when project modules
# are imported first, the bug is project-side. If it fails here too,
# the bug is in the Python environment itself.
script = f"""
import yaml
from pathlib import Path
try:
    with open({str(yaml_path)!r}, 'r', encoding='utf-8') as fh:
        data = yaml.safe_load(fh)
    print('CLEAN_SUBPROCESS_OK type=' + type(data).__name__)
except BaseException as exc:
    print(f'CLEAN_SUBPROCESS_FAILED: {{type(exc).__name__}}: {{exc}}')
"""
result = subprocess.run(
    [sys.executable, "-c", script],
    capture_output=True,
    text=True,
    cwd=repo_root,
)
print("stdout:", result.stdout.strip())
print("stderr:", result.stderr.strip()[:500])

# ---------------------------------------------------------------------------
section("5. Repeat AFTER importing flat_cell_diagnostic")
# ---------------------------------------------------------------------------
print("Importing attacks.impact.flat_cell_diagnostic ...")
sys.path.insert(0, str(repo_root / "src"))
try:
    fcd = importlib.import_module("attacks.impact.flat_cell_diagnostic")
    print(f"imported, _strict_load_yaml at {fcd._strict_load_yaml.__code__.co_filename}")
except BaseException as exc:
    print(f"import failed: {type(exc).__name__}: {exc}")
    sys.exit(0)

# After the project import, repeat the load via the SAME helper the
# test uses.
print("\nAttempt 2: fcd._strict_load_yaml(null.yaml)")
try:
    data = fcd._strict_load_yaml(yaml_path)
    print(f"OK -> type={type(data).__name__} keys={list(data.keys())[:5]}")
except BaseException as exc:
    print(f"FAILED: {type(exc).__name__}: {exc}")

# Verify yaml objects haven't been swapped.
print(f"\nPost-import yaml.__file__         = {yaml.__file__!r}")
print(f"Post-import id(yaml.reader.Reader) = {id(yaml.reader.Reader)}")
print(
    f"Post-import Reader.forward.__code__.co_filename = {yaml.reader.Reader.forward.__code__.co_filename!r}"
)

# ---------------------------------------------------------------------------
section("6. Done")
# ---------------------------------------------------------------------------
print("Paste this entire output back.")
