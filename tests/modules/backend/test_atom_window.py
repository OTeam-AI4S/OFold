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

r"""Behaviour of ofold.modules.backend.atom_window: atom-token pooling and window gathers."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor

from ofold.modules.atom.nested import packed_local_atom_layout
from ofold.modules.backend.atom_window import (
    atom_to_token_mean,
    token_pair_to_atom_window_gather,
    token_to_atom_broadcast,
)
from tests.modules import require_oops

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestAtomWindowBackend:
    @pytest.mark.parametrize(
        ("backend", "dtype"),
        [("eager", dtype) for dtype in DTYPES] + [("oops", dtype) for dtype in DTYPES if dtype != torch.float64],
    )
    def test_masked_token_mean(self, backend: str, dtype: torch.dtype) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if backend == "oops":
            if device != "cuda":
                pytest.skip("OOps atom index reductions require CUDA")
            require_oops("atom_to_token_mean")
        atom = torch.tensor(
            [[[1.0, 2.0], [torch.nan, 6.0], [32768.0, 10.0], [32768.0, 14.0]]],
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        mapping = torch.tensor([[0, 0, 1, 1]], device=device)
        mask = torch.tensor([[True, False, True, True]], device=device)
        ref = torch.empty(1, 3, 1, device=device, dtype=dtype)

        actual = atom_to_token_mean(atom, mapping, token_reference=ref, atom_mask=mask, backend=backend)
        expected = atom.new_tensor([[[1.0, 2.0], [32768.0, 12.0], [0.0, 0.0]]])
        torch.testing.assert_close(actual, expected)

        grad = torch.autograd.grad(actual.float().sum(), atom)[0]
        expected_grad = atom.new_tensor([[[1.0, 1.0], [0.0, 0.0], [0.5, 0.5], [0.5, 0.5]]])
        torch.testing.assert_close(grad, expected_grad)

    @pytest.mark.parametrize("backend", ["eager", "auto"])
    def test_short_atom_mapping(self, backend: str) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        atom = torch.tensor([[1.0], [2.0], [30.0]], device=device)
        mapping = torch.tensor([0, 0], device=device)
        with pytest.raises(ValueError):
            atom_to_token_mean(atom, mapping, token_reference=atom.new_empty(1, 1), atom_mask=None, backend=backend)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_weighted_token_mean(self, dtype: torch.dtype) -> None:
        atom = torch.tensor([[2.0], [6.0]], dtype=dtype)
        weights = torch.tensor([0.25, 0.75], dtype=torch.float64)
        actual = atom_to_token_mean(
            atom, torch.tensor([0, 0]), token_reference=torch.empty(1, 1), atom_mask=weights, backend="eager"
        )
        expected = (atom.double().T @ weights / weights.sum()).to(atom.dtype).reshape(1, 1)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_token_broadcast_parity(self, dtype: torch.dtype) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        token = torch.randn(2, 3, 4, device=device, dtype=dtype, requires_grad=True)
        mapping = torch.tensor([[2, 0, 1, 1], [0, 2, 2, 1]], device=device)

        actual = token_to_atom_broadcast(token, mapping, backend="auto")
        expected = token_to_atom_broadcast(token.detach(), mapping, backend="eager")
        torch.testing.assert_close(actual, expected)
        grad = torch.autograd.grad(actual.float().square().sum(), token)[0]
        assert torch.isfinite(grad).all()

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_shared_atom_indices(self, dtype: torch.dtype, batch_first: bool) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        parts = [torch.randn(n, 4, device=device, dtype=dtype, requires_grad=True) for n in (2, 3)]
        token = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first)
        mapping = torch.tensor([1, 0, 1], device=device)
        actual = token_to_atom_broadcast(token, mapping, backend="auto")
        expected = torch.stack([part.index_select(0, mapping) for part in parts], dim=0 if batch_first else 1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), parts), torch.autograd.grad(expected.sum(), parts))

    @pytest.mark.parametrize("same_mapping", [False, True])
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_pair_window_gather(self, same_mapping: bool, dtype: torch.dtype) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pair = torch.randn(2, 3, 3, 2, device=device, dtype=dtype, requires_grad=True)
        mapping = torch.tensor([[0, 1, 2, 0], [2, 0, 1, 2]], device=device)
        if same_mapping:
            mapping[1] = mapping[0]

        actual = token_pair_to_atom_window_gather(pair, mapping, num_query_atoms=2, num_key_atoms=2, backend="auto")
        expected = torch.stack(
            [
                token_pair_to_atom_window_gather(sample, indices, num_query_atoms=2, num_key_atoms=2, backend="eager")
                for sample, indices in zip(pair, mapping, strict=True)
            ]
        )
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual.float().square().sum(), pair, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected.float().square().sum(), pair)[0]
        torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.parametrize("pair_first", [True, False])
    @pytest.mark.parametrize("mapping_first", [True, False])
    def test_prepared_window_mapping(self, pair_first: bool, mapping_first: bool) -> None:
        parts = [torch.randn(n, n, 2, requires_grad=True) for n in (3, 4)]
        indices = [torch.tensor([1, 0]), torch.tensor([2, 0, 1, 3])]
        pair = NestedTensor(parts, ragged_dims=(0, 1), batch_first=pair_first)
        mapping = NestedTensor(indices, ragged_dims=(0,), batch_first=mapping_first)
        mask = NestedTensor([torch.ones_like(row, dtype=torch.bool) for row in indices], ragged_dims=(0,))
        layout = packed_local_atom_layout(mask, 2, 2, lambda start, extent: start)

        windows = token_pair_to_atom_window_gather(
            pair, mapping, num_query_atoms=2, num_key_atoms=2, packed_layout=layout
        )
        expected = tuple(p[m.view(-1, 2, 1), m.view(-1, 1, 2)] for p, m in zip(parts, indices, strict=True))
        torch.testing.assert_close(windows.unbind(0 if mapping_first else 1), expected)
        grad = torch.autograd.grad(windows.values().sum(), parts)
        torch.testing.assert_close(grad, torch.autograd.grad(sum(x.sum() for x in expected), parts))

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("batch_axis", [None, 0, 1], ids=["dense", "batch-first", "batch-second"])
    def test_shared_window_mapping(self, dtype: torch.dtype, batch_axis: int | None) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sizes = (3, 3) if batch_axis is None else (3, 4)
        parts = [torch.randn(n, n, 2, device=device, dtype=dtype, requires_grad=True) for n in sizes]
        pair = (
            torch.stack(parts)
            if batch_axis is None
            else NestedTensor(parts, ragged_dims=(0, 1), batch_first=batch_axis == 0)
        )
        mapping = torch.tensor([0, 1, 1, 2], device=device)
        windows = token_pair_to_atom_window_gather(pair, mapping, num_query_atoms=2, num_key_atoms=4)
        actual = windows if batch_axis is None else torch.stack(windows.unbind(batch_axis))
        queries = mapping.reshape(2, 2, 1)
        keys = torch.tensor([[0, 0, 1, 1], [1, 1, 2, 0]], device=device)
        expected = torch.stack([part[queries, keys[:, None, :]] for part in parts])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), parts), torch.autograd.grad(expected.sum(), parts))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_nested_token_mean(self, dtype: torch.dtype, batch_first: bool) -> None:
        parts = [torch.randn(n, 4, dtype=dtype, requires_grad=True) for n in (3, 5)]
        atoms = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first)
        mappings = NestedTensor(
            [torch.tensor([0, 1, 1]), torch.tensor([0, 0, 1, 2, 2])], ragged_dims=(0,), batch_first=batch_first
        )
        refs = NestedTensor([torch.empty(2, 1), torch.empty(3, 1)], ragged_dims=(0,), batch_first=batch_first)
        masks = NestedTensor(
            [torch.tensor([True, False, True]), torch.ones(5, dtype=torch.bool)],
            ragged_dims=(0,),
            batch_first=batch_first,
        )

        actual = atom_to_token_mean(atoms, mappings, token_reference=refs, atom_mask=masks, backend="eager")
        first, second = parts
        expected = first[[0, 2]], torch.stack((second[:2].mean(0), second[2], second[3:].mean(0)))
        torch.testing.assert_close(actual.unbind(0 if batch_first else 1), expected)
        grad = torch.autograd.grad(actual.values().sum(), parts)
        torch.testing.assert_close(grad, torch.autograd.grad(sum(x.sum() for x in expected), parts))
