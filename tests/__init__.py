"""Stub streamlit/plotly ONLY when they are not installed (import-smoke tests in minimal environments)."""
import sys
from unittest.mock import MagicMock

for name in ("streamlit", "plotly", "plotly.express", "plotly.graph_objects"):
    try:
        __import__(name)
    except ImportError:
        sys.modules[name] = MagicMock()
