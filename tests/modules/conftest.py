# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Callable

import chanfig
import pytest
from torch import nn

from ofold.model.base import Model


@pytest.fixture
def enable_checkpointing() -> Callable[[nn.Module], None]:
    def enable(module: nn.Module) -> None:
        model = Model(chanfig.Config())
        model.add_module("layer", module)
        model.gradient_checkpointing_enable()

    return enable
