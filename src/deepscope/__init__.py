"""DeepScope — a deep research agent with citation verification, built on smolagents."""

from __future__ import annotations

import os

__version__ = "0.1.0"

# litellm otherwise downloads its model price map over the network the first
# time a model is used: several seconds of latency, and a timeout warning on
# restricted networks. We ship our own price table in models.py, so the remote
# map is unnecessary. Must be set before litellm is imported.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

__all__ = ["__version__"]
