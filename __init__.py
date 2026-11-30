"""BSAI standalone build of the Spark-H3 ComfyUI node.

Upstream: https://github.com/zechengtang/Spark-H3
This build keeps the upstream node ids intact and adds:

* ``MiniMaxH3SparkAttentionAuto`` - picks the kernel that matches the local GPU
  (SM86 / SM89 / SM120) and falls back to dense attention otherwise;
* ``BSAIH3SparkKernelStatus`` - read-only diagnostics;
* a multi-architecture wheelhouse plus an installer that auto-selects the
  matching ``spark-h3-kitchen`` wheel at install time.
"""

from __future__ import annotations

__version__ = "0.2.39+bsai.1"

if __package__:
    from .comfyui_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
else:  # pytest/importlib may load a custom-node root as ``__init__``.
    from comfyui_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

try:
    if __package__:
        from .bsai_spark_status import (
            NODE_CLASS_MAPPINGS as _STATUS_NODES,
            NODE_DISPLAY_NAME_MAPPINGS as _STATUS_NAMES,
        )
    else:
        from bsai_spark_status import (
            NODE_CLASS_MAPPINGS as _STATUS_NODES,
            NODE_DISPLAY_NAME_MAPPINGS as _STATUS_NAMES,
        )
except Exception as _status_error:  # diagnostics must never block the nodes
    print(f"[BSAI-Spark] status node unavailable: {_status_error}")
else:
    NODE_CLASS_MAPPINGS = dict(NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS = dict(NODE_DISPLAY_NAME_MAPPINGS)
    NODE_CLASS_MAPPINGS.update(_STATUS_NODES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_STATUS_NAMES)

WEB_DIRECTORY = "./web"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
    "__version__",
]
