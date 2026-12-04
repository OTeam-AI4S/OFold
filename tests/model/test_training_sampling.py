# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Training MSA and recycle sampling behavior."""

import pytest
import torch

from ofold.model import OFoldConfig, OFoldModel, OFoldProcessor


def _example(peptide):
    model = (
        OFoldModel(
            OFoldConfig(
                single_size=16,
                pair_size=8,
                num_recycles=4,
                template=None,
                trunk={
                    "num_pairformer_blocks": 1,
                    "num_pair_attention_heads": 2,
                    "trunk_triangle_multiplication_hidden_size": 8,
                    "trunk_triangle_attention_head_size": 4,
                    "num_trunk_triangle_attention_heads": 2,
                    "msa_size": 8,
                    "num_msa_stages": 1,
                    "msa_outer_product_hidden_size": 4,
                    "num_msa_attention_heads": 2,
                    "msa_attention_head_size": 4,
                    "msa_triangle_multiplication_hidden_size": 8,
                    "msa_triangle_attention_head_size": 4,
                    "num_msa_triangle_attention_heads": 2,
                },
                input_embeddings={
                    "atom_hidden_size": 16,
                    "atom_pair_hidden_size": 8,
                    "num_atom_encoder_blocks": 1,
                    "num_atom_encoder_attention_heads": 2,
                },
                denoiser={
                    "atom_hidden_size": 16,
                    "atom_pair_hidden_size": 8,
                    "token_hidden_size": 16,
                    "num_token_encoder_blocks": 1,
                    "num_token_encoder_attention_heads": 4,
                    "num_atom_encoder_blocks": 1,
                    "num_atom_encoder_attention_heads": 2,
                    "num_atom_decoder_blocks": 1,
                    "num_atom_decoder_attention_heads": 2,
                },
                confidence={
                    "num_pairformer_blocks": 1,
                    "triangle_multiplication_hidden_size": 8,
                    "triangle_attention_head_size": 4,
                    "num_triangle_attention_heads": 2,
                    "num_pair_attention_heads": 2,
                },
            )
        )
        .eval()
        .set_backend("eager")
    )
    # Keep recycled representations observable when comparing pass counts.
    with torch.no_grad():
        model.pair_recycle_projection.weight.fill_(0.02)
        model.single_recycle_projection.weight.fill_(0.02)
    structure = peptide("ALA", "GLY", "LYS")
    processor = OFoldProcessor.from_model(model)
    prepared = processor.prepare_input(structure)
    features = prepared.features
    n = features.token_mask.shape[-1]
    features.msa_tokens = torch.arange(8).view(1, 8, 1).expand(1, 8, n).clone()
    features.msa_deletion_counts = torch.zeros((1, 8, n))
    return model, features, processor.prepare_target(structure, prepared=prepared)


def _forward(model, features, target, seed, **options):
    return model(features, target, generator=torch.Generator().manual_seed(seed), **options)


def test_one_msa_row_is_query(peptide):
    model, features, target = _example(peptide)
    sampled = _forward(model, features, target, 23, num_recycles=2, msa_max_rows=1)
    explicit = _forward(model, features, target, 23, num_recycles=2, msa_indices=(torch.tensor([0]), torch.tensor([0])))
    torch.testing.assert_close(sampled.pair, explicit.pair)


def test_sampled_msa_and_recycles_are_reproducible(peptide):
    model, features, target = _example(peptide)
    options = {"sample_recycles": True, "msa_max_rows": 3}
    first = _forward(model, features, target, 7, **options)
    repeated = _forward(model, features, target, 7, **options)
    torch.testing.assert_close(first.pair, repeated.pair)
    torch.testing.assert_close(first.coordinates, repeated.coordinates)
    alternatives = [_forward(model, features, target, seed, **options).pair for seed in (8, 9, 10)]
    assert any(not torch.equal(first.pair, other) for other in alternatives)


def test_msa_options_reject_conflicts(peptide):
    model, features, target = _example(peptide)
    with pytest.raises(ValueError):
        _forward(model, features, target, 3, num_recycles=1, msa_max_rows=1, msa_indices=(torch.tensor([0]),))
    with pytest.raises(ValueError):
        _forward(model, features, target, 3, msa_max_rows=0)


def test_msa_row_cap_and_query(peptide):
    model, features, target = _example(peptide)
    sampled = _forward(model, features, target, 31, num_recycles=1, msa_max_rows=2)
    choices = [torch.tensor([0])] + [torch.tensor([0, i]) for i in range(1, 8)]
    references = [
        _forward(model, features, target, 31, num_recycles=1, msa_indices=(indices,)).pair for indices in choices
    ]
    assert any(torch.allclose(sampled.pair, reference, atol=1e-5, rtol=1e-5) for reference in references)


def test_ragged_batch_samples_each_query(peptide):
    from danling.tensors import NestedTensor

    from ofold.model.training import collate

    model, first, first_target = _example(peptide)
    processor = OFoldProcessor.from_model(model)
    structure = peptide("ALA", "GLY")
    prepared = processor.prepare_input(structure)
    second = prepared.features
    n = second.token_mask.shape[-1]
    second.msa_tokens = torch.arange(5).view(1, 5, 1).expand(1, 5, n).clone()
    second.msa_deletion_counts = torch.zeros((1, 5, n))
    features = collate([first, second])
    target = collate([first_target, processor.prepare_target(structure, prepared=prepared)])
    indices = NestedTensor([torch.tensor([0]), torch.tensor([0])], ragged_dims=(0,), batch_first=True)
    sampled = _forward(model, features, target, 41, num_recycles=1, msa_max_rows=1)
    explicit = _forward(model, features, target, 41, num_recycles=1, msa_indices=(indices,))
    for actual, reference in zip(sampled.pair.unbind(0), explicit.pair.unbind(0), strict=True):
        torch.testing.assert_close(actual, reference)


def test_ragged_batch_sampling_is_reproducible(peptide):
    from ofold.model.training import collate

    model, first, first_target = _example(peptide)
    processor = OFoldProcessor.from_model(model)
    structure = peptide("ALA", "GLY")
    prepared = processor.prepare_input(structure)
    second = prepared.features
    n = second.token_mask.shape[-1]
    second.msa_tokens = torch.arange(5).view(1, 5, 1).expand(1, 5, n).clone()
    second.msa_deletion_counts = torch.zeros((1, 5, n))
    features = collate([first, second])
    target = collate([first_target, processor.prepare_target(structure, prepared=prepared)])
    first_result = _forward(model, features, target, 47, num_recycles=2, msa_max_rows=3)
    second_result = _forward(model, features, target, 47, num_recycles=2, msa_max_rows=3)
    for actual, reference in zip(first_result.pair.unbind(0), second_result.pair.unbind(0), strict=True):
        torch.testing.assert_close(actual, reference)
