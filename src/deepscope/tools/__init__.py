"""Custom smolagents tools.

Only ``Tool`` subclasses are defined here, never free-form code execution.
Each tool declares its schema as class attributes because smolagents validates
those at class-definition time.
"""

from deepscope.tools.fetch import FetchUrlTool
from deepscope.tools.search import WebSearchTool

__all__ = ["FetchUrlTool", "WebSearchTool"]
