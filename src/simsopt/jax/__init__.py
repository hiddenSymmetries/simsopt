"""Opt-in JAX-accelerated Biot-Savart magnetic field subpackage for simsopt."""

from ._device import ensure_x64, resolve_device
from .biotsavart import biot_savart_B, group_coil_data

__all__ = [
    "biot_savart_B",
    "ensure_x64",
    "group_coil_data",
    "resolve_device",
]

ensure_x64()
