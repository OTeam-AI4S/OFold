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
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Reusable diffusion schedules, samplers, and conditioning components."""

from __future__ import annotations

from .conditioning import PairwiseConditioning, SingleConditioning, condition_pair
from .edm import EdmPreconditioner, edm_loss_weight
from .loss import edm_denoising_loss, resolved_atom_mask, smooth_lddt_loss, smooth_lddt_loss_with_counts
from .sampling import (
    CoordinateDenoiseContext,
    CoordinateEdmSampler,
    HeunCoordinateEdmSampler,
    UnaugmentedCoordinateEdmSampler,
    denoise_coordinates,
)
from .schedule import EdmScheduler, karras_noise_schedule
from .types import CoordinateDenoiseFn, CoordinateDenoisingInput, CoordinateDenoisingOutput
