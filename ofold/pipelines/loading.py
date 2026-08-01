# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofold.valtech.ai/about/license-faq/>.

r"""Load the OFold pipeline from a model repository."""

from __future__ import annotations

from os import PathLike
from typing import TYPE_CHECKING

import torch

from ..modules.backend import Backend

if TYPE_CHECKING:
    from ..model.pipeline import OFoldPipeline


def pipeline(
    model: str | PathLike[str],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    backend: Backend | None = None,
) -> OFoldPipeline:
    r"""
    Load the OFold pipeline from a local model repository directory or Hugging Face Hub repository id.

    Args:
        model: Local model repository directory or Hugging Face Hub model repository id.
        device: Device to load onto. Defaults to CPU.
        dtype: Floating-point dtype override. ``None`` preserves the restored model dtypes and
            the saved processor output dtypes.
        backend: Model-wide operator backend request.

    Returns:
        The loaded OFold pipeline.
    """
    return load_pipeline(model, device=device, dtype=dtype, backend=backend)


def load_pipeline(
    repository: str | PathLike[str],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    backend: Backend | None = None,
) -> OFoldPipeline:
    r"""Load the OFold pipeline from a local repository directory or Hugging Face Hub repository id."""
    from ..model.pipeline import OFoldPipeline

    return OFoldPipeline.from_pretrained(
        repository,
        device=device,
        dtype=dtype,
        backend=backend,
    )
