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

r"""
Checkpoint tensor transforms, ``ConvertConfig``, and OFold checkpoint conversion.

OFold sequence features and learned token axes use the 72 canonical classes of ``ofold.data.tokenization.TOKENS``.
Weights trained on an upstream vocabulary are regenerated onto that axis at conversion with MultiMolecule's
``convert_word_embeddings``: classes the checkpoint knows are copied, new classes drawn from N(0, 0.02), and
ambiguity codes and unknown tokens are the mean of their member rows. Whole-vector normalizations over raw canonical
feature planes fold their checkpoint normalization and linear projections while preserving the upstream feature moments.

Attributes:
    VOCAB_MAPPING: Per canonical class with members, its member classes (MultiMolecule's protein, RNA and DNA tables
        in canonical spelling).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import cast

import chanfig
import torch
from accelerate import init_empty_weights
from multimolecule.tokenisers.dna.utils import VOCAB_MAPPING as DNA_VOCAB_MAPPING
from multimolecule.tokenisers.protein.utils import VOCAB_MAPPING as PROTEIN_VOCAB_MAPPING
from multimolecule.tokenisers.rna.utils import VOCAB_MAPPING as RNA_VOCAB_MAPPING
from multimolecule.tokenisers.utils import convert_word_embeddings
from torch import Tensor
from torch.distributed.checkpoint import FileSystemReader, load

from ..data.tokenization import TOKEN_INDEX, TOKENS
from ..errors import SourceRef, fail
from ..modules.moe import MoEExperts
from .config import OFoldConfig, OFoldInteractionConfig, OFoldTemplateConfig
from .model import OFoldModel
from .pipeline import OFoldPipeline
from .processor import OFoldProcessor

VOCAB_MAPPING: Mapping[str, tuple[str, ...]] = {
    **{token: tuple(members) for token, members in PROTEIN_VOCAB_MAPPING.items()},
    **{
        f"{prefix}{token}": tuple(f"{prefix}{member}" for member in members)
        for prefix, table in (("RNA_", RNA_VOCAB_MAPPING), ("DNA_", DNA_VOCAB_MAPPING))
        for token, members in table.items()
        if f"{prefix}{token}" in TOKEN_INDEX
    },
}


class ConvertConfig(chanfig.Config):
    r"""Base configuration for converting upstream checkpoints into OFold model repositories."""

    checkpoint_path: str = ""
    output_dir: str = ""


def canonical_word_embeddings(
    *embeddings: Tensor,
    vocabulary: Sequence[str],
    aliases: Mapping[str, str] | None = None,
    dim: int = 0,
) -> tuple[Tensor, ...]:
    r"""
    Regenerate checkpoint tensors indexed by ``vocabulary`` along ``dim`` onto the 72 canonical classes.

    ``vocabulary`` names each checkpoint row in canonical spelling. Rows of classes the checkpoint knows are copied,
    new classes are drawn from N(0, 0.02) (biases zero), and ambiguity codes and unknown tokens are the mean of their
    member rows (MultiMolecule ``convert_word_embeddings``, seed 1016). Each alias copies the row of its mapped
    canonical token. Dtypes are kept.
    """
    moved = [embedding.movedim(dim, 0) for embedding in embeddings]
    converted = convert_word_embeddings(
        *moved, old_vocab=list(vocabulary), new_vocab=list(TOKENS), vocab_mapping=VOCAB_MAPPING
    )
    result = tuple(
        new.to(old.dtype).movedim(0, dim).contiguous() for new, old in zip(converted, embeddings, strict=True)
    )
    if aliases is not None:
        for tensor in result:
            for alias, token in aliases.items():
                tensor.select(dim, TOKEN_INDEX[alias]).copy_(tensor.select(dim, TOKEN_INDEX[token]))
    return result


def source_vocabulary_projection(
    source_index: Mapping[str, int],
    aliases: Mapping[str, str] | None = None,
) -> Tensor:
    r"""Express each canonical category as coefficients on a checkpoint's vocabulary."""
    mapping = torch.zeros(len(source_index), len(TOKENS))
    for column, token in enumerate(TOKENS):
        if aliases is not None:
            token = aliases.get(token, token)
        members = (token,) if token in source_index else VOCAB_MAPPING.get(token, ())
        if members and all(member in source_index for member in members):
            mapping[[source_index[member] for member in members], column] = 1 / len(members)
    return mapping


def canonicalize_feature_projections(
    state: dict[str, Tensor],
    *,
    normalization: str,
    projections: tuple[str, ...],
    target: str,
    feature_transform: Tensor,
) -> None:
    r"""
    Fold a checkpoint's feature transform, LayerNorm and subsequent linear projections into canonical state.

    The feature transform maps a canonical suffix into the checkpoint's feature basis. The prefix is the
    identity. The converted state stores the suffix's normalization moments on canonical axes. The new
    projection emits the original linear outputs concatenated in the supplied order.
    """
    norm_key = normalization + "weight"
    norm_bias_key = normalization + "bias"
    weight_keys = tuple(prefix + "weight" for prefix in projections)
    bias_keys = tuple(prefix + "bias" for prefix in projections)
    scale = state[norm_key]
    weights = tuple(state[key] for key in weight_keys)
    norm_bias = state.get(norm_bias_key)
    biases = tuple(state.get(key) for key in bias_keys)
    ref = SourceRef("checkpoint", 0, item=norm_key)
    if not weights:
        fail("checkpoint_invalid", ref, reason="at least one projection is required")
    if feature_transform.ndim != 2 or not all(feature_transform.shape):
        fail("checkpoint_invalid", ref, reason="the feature transform must have nonempty source and canonical axes")
    old_feature_size = feature_transform.shape[0]
    width = scale.numel()
    if scale.ndim != 1 or width < old_feature_size or any(w.ndim != 2 or w.shape[-1] != width for w in weights):
        fail(
            "checkpoint_invalid",
            ref,
            reason="conditioner normalization and projection widths do not match the feature transform",
        )
    if norm_bias is not None and norm_bias.shape != scale.shape:
        fail("checkpoint_invalid", ref, reason="conditioner normalization bias must match its weight")
    if any(bias is not None and bias.shape != (weight.shape[0],) for weight, bias in zip(weights, biases, strict=True)):
        fail("checkpoint_invalid", ref, reason="conditioner projection biases must match their output widths")
    identity_size = width - old_feature_size

    transform = feature_transform.to(device="cpu", dtype=torch.float64)
    ones = transform.new_ones(old_feature_size)
    origin = torch.linalg.lstsq(transform, ones, driver="gelsd").solution
    if not torch.allclose(transform @ origin, ones, rtol=1e-10, atol=1e-10):
        fail("checkpoint_invalid", ref, reason="the feature transform cannot represent a common normalization mean")

    first = weights[0]
    calculation_weight = torch.cat(tuple(weight.to(transform) for weight in weights), dim=0)
    scaled_weight = calculation_weight * scale.to(calculation_weight)
    canonical_weight = torch.cat(
        (scaled_weight[:, :identity_size], scaled_weight[:, identity_size:] @ transform), dim=-1
    )
    moment_dtype = torch.float64 if first.dtype == torch.float64 else torch.float32
    # Keep the fused projection in FP32 when the checkpoint stored BF16/FP16 tensors.
    # Upstream loads those tensors into FP32 Parameters before LN+Linear; writing the
    # fold back with `.to(first)` would requantize and diverge from that compute.
    weight_dtype = torch.float32 if first.dtype in (torch.float16, torch.bfloat16) else first.dtype
    converted = {
        target + "feature_sum": transform.sum(dim=0).to(device=first.device, dtype=moment_dtype),
        target + "feature_gram": (transform.T @ transform).to(device=first.device, dtype=moment_dtype),
        target + "feature_origin": origin.to(device=first.device, dtype=moment_dtype),
        target + "normalization_width": torch.tensor(width, dtype=torch.int64, device=first.device),
        target + "weight": canonical_weight.to(device=first.device, dtype=weight_dtype),
    }
    if norm_bias is not None or any(bias is not None for bias in biases):
        bias = torch.cat(
            tuple(
                calculation_weight.new_zeros(weight.shape[0]) if bias is None else bias.to(calculation_weight)
                for weight, bias in zip(weights, biases, strict=True)
            ),
            dim=0,
        )
        if norm_bias is not None:
            bias = bias + calculation_weight @ norm_bias.to(calculation_weight)
        converted[target + "bias"] = bias.to(device=first.device, dtype=weight_dtype)

    for key in (norm_key, norm_bias_key, *weight_keys, *bias_keys):
        state.pop(key, None)
    state.update(converted)


_SOURCE_TOKENS = (*"ARNDCQEGHILKMFPSTWYVX", *(f"RNA_{x}" for x in "AGCUN"), *(f"DNA_{x}" for x in "AGCTN"), "-")
_SOURCE_ALIASES = {"OTHER": "X"}


class OFoldConvertConfig(ConvertConfig):
    r"""CLI configuration for converting an OFold checkpoint into an OFold repository."""

    medium: bool = False
    online: bool = False
    interactions: bool | None = None


def convert_ofold_checkpoint(
    checkpoint_path: str | PathLike[str],
    output_dir: str | PathLike[str],
    *,
    medium: bool = False,
    ema: bool = True,
    interactions: bool | Mapping[str, object] | None = None,
) -> None:
    r"""Convert an OFold checkpoint into an OFold model repository."""
    model = convert_ofold_model(
        checkpoint_path,
        medium=medium,
        ema=ema,
        interactions=interactions,
    )
    pipeline = OFoldPipeline(model=model, processor=OFoldProcessor.from_model(model))
    pipeline.save(output_dir)


def convert_ofold_model(
    checkpoint_path: str | PathLike[str],
    *,
    medium: bool = False,
    ema: bool = True,
    interactions: bool | Mapping[str, object] | None = None,
) -> OFoldModel:
    r"""Load and convert Base, Medium/High, or Interaction-Constraint parameters."""
    reference_state, metadata_interactions = _load_reference_bundle(checkpoint_path, ema=ema)
    has_site = "interaction_site.weight" in reference_state
    has_contact = "interaction_contact.weight" in reference_state
    if has_site != has_contact:
        missing = "interaction_contact.weight" if has_site else "interaction_site.weight"
        fail(
            "checkpoint_invalid",
            SourceRef("checkpoint", 0, item=missing),
            reason="checkpoint must provide both interaction_site.weight and interaction_contact.weight",
        )
    interaction_cfg = _resolve_converted_interactions(
        interactions,
        detected=has_site,
        metadata_config=metadata_interactions,
    )
    config = _config_from_variant(medium=medium, interactions=interaction_cfg)
    with init_empty_weights(include_buffers=False):
        model = OFoldModel(config)
    state = translate_ofold_state(model, reference_state)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def translate_ofold_state(
    model: OFoldModel,
    reference_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    r"""Map OFold token features to the shared vocabulary and pack routed expert projections."""
    config = model.config
    state = dict(reference_state)
    del reference_state  # Let the converter release individual expert tensors as it packs them.
    for key in (
        "single_init_projection.weight",
        "msa_trunk.token_projection.weight",
        "confidence_head.pair_embedder.pair_left_projection.weight",
        "confidence_head.pair_embedder.pair_right_projection.weight",
    ):
        state[key] = _convert_token_feature_axis(state[key], config.single_size)
    key = "msa_trunk.msa_projection.weight"
    (tokens,) = convert_ofold_token_axis(state[key][:, :-2], dim=-1)
    state[key] = torch.cat((tokens, state[key][:, -2:]), dim=-1)
    key = "template_embedder.template_projection.weight"
    source = state[key]
    start = cast(OFoldTemplateConfig, config.template).num_distogram_bins + 1
    first, second = convert_ofold_token_axis(
        source[:, start : start + len(_SOURCE_TOKENS)],
        source[:, start + len(_SOURCE_TOKENS) : start + 2 * len(_SOURCE_TOKENS)],
        dim=-1,
    )
    state[key] = torch.cat((source[:, :start], first, second, source[:, start + 2 * len(_SOURCE_TOKENS) :]), dim=-1)
    prefix = "coordinate_denoiser.conditioner."
    canonicalize_feature_projections(
        state,
        normalization=prefix + "single_norm.",
        projections=(prefix + "single_projection.",),
        target=prefix + "single_projection.",
        feature_transform=_conditioner_transform(),
    )
    for path, module in model.named_modules():
        if not isinstance(module, MoEExperts):
            continue
        for name, weight in module.named_parameters(recurse=False):
            projection = name.removesuffix("_weight")
            state[f"{path}.{name}"] = torch.stack(
                [state.pop(f"{path}.experts.{i}.{projection}_projection.weight") for i in range(weight.shape[0])]
            )
    return state


def load_reference_state(checkpoint_path: str | PathLike[str], *, ema: bool = True) -> dict[str, Tensor]:
    r"""Read an exported model or the model and EMA tensors from a training checkpoint."""
    return _load_reference_bundle(checkpoint_path, ema=ema)[0]


def _load_reference_bundle(
    checkpoint_path: str | PathLike[str], *, ema: bool = True
) -> tuple[dict[str, Tensor], Mapping[str, object] | None]:
    r"""Read model tensors together with any embedded ``interaction_schema.config`` metadata."""
    path = Path(checkpoint_path).expanduser()
    if path.is_file():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        interaction_meta: Mapping[str, object] | None = None
        if isinstance(checkpoint, Mapping):
            meta = checkpoint.get("ofoldx_model")
            if isinstance(meta, Mapping):
                schema = meta.get("interaction_schema")
                if isinstance(schema, Mapping) and isinstance(schema.get("config"), Mapping):
                    interaction_meta = schema["config"]
            if "model" in checkpoint and isinstance(checkpoint["model"], Mapping):
                return dict(checkpoint["model"]), interaction_meta
        return dict(checkpoint), interaction_meta
    metadata = FileSystemReader(path).read_metadata().state_dict_metadata
    model_prefix = "model.adapter.core."
    ema_prefix = "ema.shadows.adapter.core."
    ema_buffer_prefix = "ema.buffer_shadows.adapter.core."
    model_names = [name for name in metadata if name.startswith(model_prefix) and hasattr(metadata[name], "size")]
    selected: dict[str, str] = {}
    for name in model_names:
        suffix = name.removeprefix(model_prefix)
        if ema and ema_prefix + suffix in metadata:
            selected[suffix] = ema_prefix + suffix
        elif ema and ema_buffer_prefix + suffix in metadata:
            selected[suffix] = ema_buffer_prefix + suffix
        else:
            selected[suffix] = name
    state = {
        name: torch.empty(metadata[name].size, dtype=metadata[name].properties.dtype) for name in selected.values()
    }
    load(state, storage_reader=FileSystemReader(path))
    return {name: state[source] for name, source in selected.items()}, None


def convert_ofold_token_axis(*sources: Tensor, dim: int) -> tuple[Tensor, ...]:
    r"""Map the OFold training vocabulary onto the canonical token axis."""
    return canonical_word_embeddings(*sources, vocabulary=_SOURCE_TOKENS, aliases=_SOURCE_ALIASES, dim=dim)


def _config_from_variant(
    *,
    medium: bool,
    interactions: OFoldInteractionConfig | Mapping[str, object] | None = None,
) -> OFoldConfig:
    r"""Build the deterministic OFold configuration for the Base or Medium/High variant."""
    if not medium:
        return OFoldConfig(interactions=interactions)
    return OFoldConfig(
        moe={},
        trunk={"msa_row_gate": {}},
        diffusion_loop={},
        interactions=interactions,
    )


def _resolve_converted_interactions(
    interactions: bool | Mapping[str, object] | None,
    *,
    detected: bool,
    metadata_config: Mapping[str, object] | None = None,
) -> OFoldInteractionConfig | None:
    r"""Resolve interaction conditioning config from explicit request or checkpoint metadata."""
    if interactions is False:
        return None
    if isinstance(interactions, Mapping):
        return OFoldInteractionConfig(dict(interactions))
    enabled = detected if interactions is None else bool(interactions)
    if not enabled:
        return None
    if metadata_config is not None:
        allowed = set(OFoldInteractionConfig())
        filtered = {k: v for k, v in metadata_config.items() if k in allowed}
        return OFoldInteractionConfig(filtered)
    return OFoldInteractionConfig()


def _conditioner_transform() -> Tensor:
    r"""Map the two canonical token planes and deletion mean to the checkpoint's feature axes."""
    index = {token: row for row, token in enumerate(_SOURCE_TOKENS)}
    vocabulary = source_vocabulary_projection(index, _SOURCE_ALIASES)
    return torch.block_diag(vocabulary, vocabulary, vocabulary.new_ones((1, 1)))


def _convert_token_feature_axis(source: Tensor, single_size: int) -> Tensor:
    r"""Map token identity and profile planes onto the canonical vocabulary."""
    profile_start = single_size + len(_SOURCE_TOKENS)
    deletion_start = profile_start + len(_SOURCE_TOKENS)
    identity, profile = convert_ofold_token_axis(
        source[..., single_size:profile_start], source[..., profile_start:deletion_start], dim=-1
    )
    return torch.cat((source[..., :single_size], identity, profile, source[..., deletion_start:]), dim=-1)


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run OFold checkpoint conversion from the command line."""
    config = OFoldConvertConfig()
    config.parse(args=argv)
    if not config.checkpoint_path or not config.output_dir:
        raise ValueError("Both --checkpoint_path and --output_dir are required")
    convert_ofold_checkpoint(
        config.checkpoint_path,
        config.output_dir,
        medium=config.medium,
        ema=not config.online,
        interactions=config.interactions,
    )


if __name__ == "__main__":
    main()
