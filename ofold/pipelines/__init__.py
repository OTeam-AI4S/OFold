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

r"""OFold structure prediction pipeline."""

from __future__ import annotations

from .constraint_report import (
    ConstraintEvaluation,
    ConstraintReport,
    ConstraintSummary,
    constraint_report_to_dict,
    constraint_report_to_json,
    evaluate_constraints,
    evaluate_prediction_constraints,
)
from .constraints import ContactConstraint, constraints_from_external, load_constraints, resolve_constraint_atoms
from .generator import resolve_generator
from .loading import load_pipeline, pipeline
from .token_bonds import (
    TokenBond,
    TokenBondEndpoint,
    apply_token_bonds,
    parse_token_bonds,
    resolve_token_bonds,
    token_bond_atom_pairs,
)

__all__ = [
    "ContactConstraint",
    "ConstraintEvaluation",
    "ConstraintReport",
    "ConstraintSummary",
    "TokenBond",
    "TokenBondEndpoint",
    "apply_token_bonds",
    "constraint_report_to_dict",
    "constraint_report_to_json",
    "constraints_from_external",
    "evaluate_constraints",
    "evaluate_prediction_constraints",
    "load_constraints",
    "load_pipeline",
    "parse_token_bonds",
    "pipeline",
    "resolve_constraint_atoms",
    "resolve_generator",
    "resolve_token_bonds",
    "token_bond_atom_pairs",
]
