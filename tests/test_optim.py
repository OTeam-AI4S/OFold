# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

"""Public behavior of MuonAdamW updates and checkpoint state."""

import copy

import pytest
import torch

from ofold.optim import MuonAdamW


def test_muon_adamw_updates_and_resumes():
    torch.manual_seed(8)
    matrix = torch.nn.Parameter(torch.randn(4, 6))
    experts = torch.nn.Parameter(torch.randn(3, 4, 6))
    adamw_matrix = torch.nn.Parameter(torch.randn(4, 6))
    adamw_reference = torch.nn.Parameter(adamw_matrix.detach().clone())
    opt = MuonAdamW(
        [{"params": [matrix, experts]}, {"params": [adamw_matrix], "use_muon": False}], lr=0.002, weight_decay=0.01
    )
    reference = torch.optim.AdamW([adamw_reference], lr=0.002, weight_decay=0.01, betas=(0.9, 0.95))
    original = matrix.detach().clone(), experts.detach().clone()
    for _ in range(2):
        for p in (matrix, experts, adamw_matrix):
            p.grad = torch.randn_like(p)
        adamw_reference.grad = adamw_matrix.grad.clone()
        opt.step()
        reference.step()
    assert not torch.equal(matrix, original[0])
    assert not torch.equal(experts, original[1])
    torch.testing.assert_close(adamw_matrix, adamw_reference)

    saved = copy.deepcopy(opt.state_dict())
    restored_params = [torch.nn.Parameter(p.detach().clone()) for p in (matrix, experts, adamw_matrix)]
    restored = MuonAdamW(
        [{"params": restored_params[:2]}, {"params": restored_params[2:], "use_muon": False}],
        lr=0.002,
        weight_decay=0.01,
    )
    restored.load_state_dict(saved)
    for first, second in zip((matrix, experts, adamw_matrix), restored_params, strict=True):
        first.grad = torch.randn_like(first)
        second.grad = first.grad.clone()
    opt.step()
    restored.step()
    for first, second in zip((matrix, experts, adamw_matrix), restored_params, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize(
    "option, value",
    [
        ("lr", float("nan")),
        ("weight_decay", float("inf")),
        ("momentum", -0.1),
        ("betas", (0.9, float("nan"))),
        ("use_muon", "false"),
    ],
)
def test_invalid_group_options_fail(option, value):
    param = torch.nn.Parameter(torch.ones(2, 2))
    with pytest.raises(ValueError):
        MuonAdamW([{"params": [param], option: value}])
