"""Version single source of truth for the closing-the-loop project.

Referenced by ``pyproject.toml``::

    [tool.setuptools.dynamic]
    version = { attr = "ctl._version.__version__" }

Bump when:
  * a new phase ships and is reflected in INFOCOM/CST&T deliverables;
  * a Wheatley-CSI dataset release changes the trace schema.
"""

__version__ = "0.3.0.dev0"  # Phase 3: link adaptation test harness enhancements and Wheatley CSI dataset generation
