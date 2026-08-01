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

r"""Training, evaluation, and fold inference Runner."""

from __future__ import annotations

from .config import DatasetConfig, EvalConfig, InferConfig, RunnerConfig
from .evaluate import CandidateEvaluation, CaseEvaluation, LigandEvaluation
from .infer import InferenceFailure, InferenceRecord, SavedPrediction
from .runner import Runner

__all__ = [
    "CandidateEvaluation",
    "CaseEvaluation",
    "DatasetConfig",
    "EvalConfig",
    "InferConfig",
    "InferenceFailure",
    "InferenceRecord",
    "LigandEvaluation",
    "Runner",
    "RunnerConfig",
    "SavedPrediction",
]
