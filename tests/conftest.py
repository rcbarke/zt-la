"""Pytest root configuration.

Empty by design. ``pyproject.toml`` already wires ``testpaths = ["tests"]``
and the ``src/`` packages are reachable through the editable install
performed by ``scripts/00_build_environment.sh``. This file exists so
pytest treats ``tests/`` as the project root for collection.
"""
