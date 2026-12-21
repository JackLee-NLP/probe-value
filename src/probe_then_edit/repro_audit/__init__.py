"""Offline-first reproducibility diagnostics for the threshold experiments.

No function in this package performs network I/O. Paid execution is isolated
in the phase_c and phase_d command modules and requires explicit opt-in.
"""

from .common import UNVERIFIABLE, canonical_hash, canonical_json

__all__ = ["UNVERIFIABLE", "canonical_hash", "canonical_json"]
