"""Gradient boosted trees in plain NumPy, small enough to read in one sitting."""

from .boost import Booster
from .table import Table

__version__ = "0.1.0"
__all__ = ["Booster", "Table"]
