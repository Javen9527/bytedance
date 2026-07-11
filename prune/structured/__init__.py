"""Structured pruning: depth (layer removal), width (head/neuron), CoMe fusion."""

from .depth import DepthPruner
from .width import WidthPruner
from .come import CoMePruner

__all__ = ["DepthPruner", "WidthPruner", "CoMePruner"]
