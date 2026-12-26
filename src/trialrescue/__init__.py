"""Diagnose a damaged field trial and find the cheapest way to repair it."""

from .layouts import complete_blocks, damage, resolvable
from .salvage import Repair, bridge, fewest_plots_to_connect, resample, resow, smallest_bridge
from .trial import (
    Diagnosis,
    Trial,
    components,
    diagnose,
    information,
    loss_test,
    pair_variances,
    read_csv,
)

__all__ = [
    "Diagnosis",
    "Repair",
    "Trial",
    "bridge",
    "complete_blocks",
    "components",
    "damage",
    "diagnose",
    "fewest_plots_to_connect",
    "information",
    "loss_test",
    "pair_variances",
    "read_csv",
    "resample",
    "resolvable",
    "resow",
    "smallest_bridge",
]
__version__ = "0.1.0"
