# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.model.tensors."""

from __future__ import annotations

import torch
from torch import Tensor, tensor

from ofold.model.tensors import OptionalTensor, TensorCollection, to_tensors


class TestTensorCollection:
    def test_to_tuple(self) -> None:
        class BaseOutput(TensorCollection):
            first: Tensor
            omitted: OptionalTensor

        class Output(BaseOutput):
            optional: OptionalTensor
            explicit_null: OptionalTensor
            last: Tensor

        first, optional, last = tensor(1), tensor(2), tensor(3)
        output = Output(last=last, explicit_null=None, optional=optional, first=first)

        assert output.to_tuple() == (first, optional, last)
        assert output["explicit_null"] is None


class TestToTensors:
    def test_mixed_record_columns(self, peptide) -> None:
        structure = peptide("GLY")
        tensors = to_tensors(structure, ("coordinates", "atomic_number"), device=torch.device("cpu"))
        assert tensors["coordinates"].shape == (len(structure.coordinates), 3)
        assert tensors["atomic_number"].tolist() == structure.system.atomic_number.tolist()
