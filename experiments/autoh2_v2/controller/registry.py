#!/usr/bin/env python3
"""Controller registry.  Only this package is agent-tunable."""

from __future__ import annotations

from .hold import HoldPolicy
from .transfer import TransferPolicy
from .wbc import WBCPolicy

POLICIES = {
    "stand_m1": HoldPolicy,
    "transfer_m2": TransferPolicy,
    "wbc_m2": WBCPolicy,
}
