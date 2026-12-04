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

r"""Configuration for OFold and shared diffusion blocks."""

from __future__ import annotations

import math

from chanfig import Config

from ..data.molecular import ELEMENTS
from ..data.tokenization import TOKENS
from ..errors import RequestRef, fail
from ..modules.moe import MoEConfig


class DistogramConfig(Config):
    r"""Configure a binned inter-token distance head."""

    num_bins: int = 64


class InputEmbeddingsConfig(Config):
    r"""Configure local reference-atom encoding for token input embeddings."""

    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    num_query_atoms: int = 32
    num_key_atoms: int = 128


class DenoiserConfig(Config):
    r"""Configure the atom and token stacks of a coordinate denoiser."""

    sigma_data: float = 16.0
    atom_hidden_size: int = 128
    atom_pair_hidden_size: int = 16
    token_hidden_size: int = 768
    num_token_encoder_blocks: int = 24
    num_token_encoder_attention_heads: int = 16
    num_atom_encoder_blocks: int = 3
    num_atom_encoder_attention_heads: int = 4
    num_atom_decoder_blocks: int = 3
    num_atom_decoder_attention_heads: int = 4
    num_query_atoms: int = 32
    num_key_atoms: int = 128


class SamplerConfig(Config):
    r"""Configure the solver and noise schedule of EDM reverse diffusion."""

    solver: str = "euler"
    num_sampling_steps: int = 200
    churn_rate: float = 0.8
    min_churn_noise_level: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5
    max_noise_level: float = 160.0
    min_noise_level: float = 4e-4
    rho: float = 7.0


class OFoldTemplateConfig(Config):
    r"""
    Configure the OFold template embedder.

    Attributes:
        hidden_size: Width of the template pair representation.
        num_blocks: Number of template pair-update blocks.
        num_distogram_bins: Number of template distance bins.
        triangle_multiplication_hidden_size: Hidden width of template triangle multiplication.
        triangle_attention_head_size: Per-head width of template triangle attention.
        num_triangle_attention_heads: Number of template triangle-attention heads.
        expansion: Feed-forward expansion factor.
        dropout: Dropout probability in the template pair-update stack.

    Examples:
        >>> from ofold.model import OFoldTemplateConfig
        >>> OFoldTemplateConfig(num_distogram_bins=16).num_distogram_bins
        16
    """

    #: Number of padded template slots used by the released embedder.
    num_template_slots = 4

    hidden_size: int = 64
    num_blocks: int = 2
    num_distogram_bins: int = 39
    triangle_multiplication_hidden_size: int = 128
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    expansion: int = 2
    dropout: float = 0.25


class OFoldTemplateDistogramConfig(DistogramConfig):
    r"""
    Configure template distance features.

    Attributes:
        num_bins: Number of template distance bins.
        min_distance: First bin's lower edge in angstroms.
        max_distance: Last bin's lower edge in angstroms.
    """

    num_bins: int = 39
    min_distance: float = 3.25
    max_distance: float = 50.75


class OFoldMsaRowGateConfig(Config):
    r"""
    Configure query-conditioned MSA row gating for outer-product mean.

    Attributes:
        hidden_size: Hidden width of the query-conditioned row scorer.
        uniform_floor: Minimum uniform weight floor mixed into the normalized row weights.
    """

    hidden_size: int = 32
    uniform_floor: float = 0.1

    def validate(self) -> None:
        super().validate()
        if self.hidden_size < 1:
            fail("value_invalid", RequestRef("hidden_size", str(self.hidden_size)), minimum=1)
        if not math.isfinite(self.uniform_floor) or not 0.0 <= self.uniform_floor <= 1.0:
            fail("value_invalid", RequestRef("uniform_floor", str(self.uniform_floor)))


class OFoldTrunkConfig(Config):
    r"""
    Configure the OFold MSA and Pairformer trunk.

    Attributes:
        num_pairformer_blocks: Number of Pairformer blocks in the trunk.
        num_pair_attention_heads: Number of heads in pair-biased attention.
        trunk_triangle_multiplication_hidden_size: Hidden width of Pairformer triangle multiplication.
        trunk_triangle_attention_head_size: Per-head width of trunk triangle attention.
        num_trunk_triangle_attention_heads: Number of trunk triangle-attention heads.
        trunk_expansion: Feed-forward expansion factor inside Pairformer blocks.
        trunk_pair_dropout: Dropout probability on the trunk pair-update path.
        checkpoint_group_size: Number of Pairformer blocks grouped per activation checkpoint.
        msa_size: Width of the projected MSA representation.
        num_msa_stages: Number of MSA stages, including the final pair-only update.
        msa_outer_product_hidden_size: Hidden width of the MSA outer-product mean.
        num_msa_attention_heads: Number of heads in MSA pair-weighted averaging.
        msa_attention_head_size: Per-head value width in MSA pair-weighted averaging. ``None`` derives it from
            ``msa_size`` and ``num_msa_attention_heads``.
        msa_triangle_multiplication_hidden_size: Hidden width of MSA-path triangle multiplication.
        msa_triangle_attention_head_size: Per-head width of MSA-path triangle attention.
        num_msa_triangle_attention_heads: Number of MSA-path triangle-attention heads.
        msa_expansion: Feed-forward expansion factor inside the MSA stack.
        msa_dropout: Dropout probability applied along the MSA path.
        msa_pair_dropout: Dropout probability on the MSA pair-update path.
        msa_row_gate: Optional query-conditioned MSA row-gating configuration.
    """

    num_pairformer_blocks: int = 32
    num_pair_attention_heads: int = 16
    trunk_triangle_multiplication_hidden_size: int = 128
    trunk_triangle_attention_head_size: int = 32
    num_trunk_triangle_attention_heads: int = 4
    trunk_expansion: int = 4
    trunk_pair_dropout: float = 0.25
    checkpoint_group_size: int = 4
    msa_size: int = 64
    num_msa_stages: int = 4
    msa_outer_product_hidden_size: int = 32
    num_msa_attention_heads: int = 8
    msa_attention_head_size: int | None = None
    msa_triangle_multiplication_hidden_size: int = 128
    msa_triangle_attention_head_size: int = 32
    num_msa_triangle_attention_heads: int = 4
    msa_expansion: int = 4
    msa_dropout: float = 0.15
    msa_pair_dropout: float = 0.25
    msa_row_gate: OFoldMsaRowGateConfig | None = None


class OFoldConfidenceConfig(Config):
    r"""
    Configure the OFold confidence head.

    Attributes:
        num_plddt_bins: Number of pLDDT confidence bins.
        num_resolved_bins: Number of resolved-atom bins.
        num_pae_bins: Number of predicted-aligned-error bins.
        num_pde_bins: Number of predicted-distance-error bins.
        distance_bin_start: Lower edge of the confidence distance grid, in angstroms.
        distance_bin_end: Upper edge of the confidence distance grid, in angstroms.
        distance_bin_step: Spacing between confidence distance bins, in angstroms.
        max_atoms_per_token: Maximum number of atoms represented for a single token.
        single_max_abs: Optional clamp on the absolute value of single-representation features.
            ``None`` disables the clamp.
        num_pairformer_blocks: Number of Pairformer blocks in the confidence trunk.
        num_pair_attention_heads: Number of attention heads used for pair-biased attention.
        triangle_multiplication_hidden_size: Hidden width of the triangle-multiplication update.
        triangle_attention_head_size: Per-head hidden width of triangle attention.
        num_triangle_attention_heads: Number of triangle-attention heads.
        expansion: Feed-forward expansion factor inside the Pairformer transition.
        pair_dropout: Dropout probability applied inside the confidence Pairformer.
        checkpoint_group_size: Number of confidence Pairformer blocks grouped per activation checkpoint.
    """

    num_plddt_bins: int = 50
    num_resolved_bins: int = 2
    num_pae_bins: int = 64
    num_pde_bins: int = 64
    distance_bin_start: float = 3.25
    distance_bin_end: float = 52.0
    distance_bin_step: float = 1.25
    max_atoms_per_token: int = 24
    single_max_abs: float | None = 512.0
    num_pairformer_blocks: int = 4
    num_pair_attention_heads: int = 16
    triangle_multiplication_hidden_size: int = 128
    triangle_attention_head_size: int = 32
    num_triangle_attention_heads: int = 4
    expansion: int = 4
    pair_dropout: float = 0.0
    checkpoint_group_size: int = 1


class OFoldMoEConfig(MoEConfig):
    r"""
    Configure the routed experts in OFold.

    Attributes:
        dense_prefix_by_target: Number of dense blocks before routing starts for each selected stack
            (``pairformer_single``, ``pairformer_pair``, ``diffusion_token``). Unlisted stacks stay
            dense. Leaving the mapping unset routes all transitions as in OFold-Medium.
        num_experts: Number of routed experts per layer.
        top_k: Number of routed experts selected per position.
        hidden_divisor: Divisor for each expert's hidden width.
        routed_scale: Scale applied to the routed expert output.
        bias_update_rate: Learning rate for the global routing bias.
        floor_ema_beta: Decay for modality-specific expert loads.
        floor_min_effective_experts: Target minimum effective experts per modality.
        floor_update_rate: Learning rate for modality-specific routing biases.
        floor_bias_decay: Decay applied to modality-specific routing biases.
        floor_max_bias: Maximum absolute modality-specific routing bias.
        floor_min_positions: Minimum positions observed before updating a modality.
    """

    dense_prefix_by_target: dict[str, int] | None = None

    def validate(self) -> None:
        super().validate()
        for target, prefix in (self.dense_prefix_by_target or {}).items():
            if target not in ("pairformer_single", "pairformer_pair", "diffusion_token") or prefix < 0:
                fail("value_invalid", RequestRef(f"dense_prefix_by_target.{target}", str(prefix)))


class OFoldDiffusionLoopConfig(Config):
    r"""
    Configure noise-conditioned token-refiner recycling in coordinate diffusion.

    Attributes:
        sigma_threshold: Noise standard deviation threshold above which extra refiner passes run.
        eval_passes: Number of token-refiner passes run at high noise during evaluation and sampling.
        train_min_passes: Minimum high-noise passes drawn during training.
        train_max_passes: Maximum high-noise passes drawn during training.
    """

    sigma_threshold: float = 16.0
    eval_passes: int = 2
    train_min_passes: int = 1
    train_max_passes: int = 10

    def validate(self) -> None:
        super().validate()
        if not math.isfinite(self.sigma_threshold) or self.sigma_threshold <= 0.0:
            fail("value_invalid", RequestRef("sigma_threshold", str(self.sigma_threshold)))
        if self.eval_passes < 1:
            fail("value_invalid", RequestRef("eval_passes", str(self.eval_passes)), minimum=1)
        if self.train_min_passes < 1:
            fail("value_invalid", RequestRef("train_min_passes", str(self.train_min_passes)), minimum=1)
        if self.train_max_passes < self.train_min_passes:
            fail(
                "value_invalid",
                RequestRef("train_max_passes", str(self.train_max_passes)),
                minimum=self.train_min_passes,
            )


class OFoldInteractionConfig(Config):
    r"""
    Configure learned ``SITE`` and ``CONTACT`` trunk interaction conditioning (schema v1).

    Attributes:
        enabled: Whether trunk interaction conditioning projections are active.
        schema_version: Semantic conditioning schema version (``1``).
        threshold: Heavy-atom distance threshold in angstroms (``4.5`` in schema v1).
        site_enabled: Whether ``SITE`` obligations are accepted and projected.
        contact_enabled: Whether ``CONTACT`` obligations are accepted and projected.
        mode_probs: Training categorical probabilities for
            ``(none, single_source, random_site, contact)``.
        site_keep_fraction: Fraction of deduplicated ``SITE`` obligations retained when sampling.
        contact_max_count: Maximum number of ``CONTACT`` pairs sampled during training.
        contact_inter_fraction: Target inter-chain fraction when drawing sampled ``CONTACT`` pairs.
        min_polymer_separation: Minimum sequence separation ``|pos_i - pos_j| > min_polymer_separation``
            required for intra-chain polymer ``CONTACT`` sampling.
        site_loss_enabled: Whether auxiliary ``L_SITE`` hinge loss is active.
        contact_loss_enabled: Whether auxiliary ``L_CONTACT`` hinge loss is active.
        site_loss_weight: Scalar multiplier for ``L_SITE``.
        contact_loss_weight: Scalar multiplier for ``L_CONTACT``.
    """

    enabled: bool = True
    schema_version: int = 1
    threshold: float = 4.5
    site_enabled: bool = True
    contact_enabled: bool = True
    mode_probs: list[float] = [0.5, 0.2, 0.2, 0.1]
    site_keep_fraction: float = 0.2
    contact_max_count: int = 4
    contact_inter_fraction: float = 0.5
    min_polymer_separation: int = 5
    site_loss_enabled: bool = True
    contact_loss_enabled: bool = True
    site_loss_weight: float = 0.6
    contact_loss_weight: float = 0.1

    def validate(self) -> None:
        super().validate()
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            fail("value_invalid", RequestRef("schema_version", str(self.schema_version)), expected=1)
        if not math.isfinite(self.threshold) or abs(self.threshold - 4.5) > 1e-9:
            fail("value_invalid", RequestRef("threshold", str(self.threshold)), expected=4.5)
        if len(self.mode_probs) != 4 or any(not math.isfinite(float(p)) or float(p) < 0.0 for p in self.mode_probs):
            fail("value_invalid", RequestRef("mode_probs", str(self.mode_probs)))
        if abs(sum(float(p) for p in self.mode_probs) - 1.0) > 1e-6:
            fail("value_invalid", RequestRef("mode_probs", str(self.mode_probs)), reason="must sum to 1")
        if not math.isfinite(self.site_keep_fraction) or not 0.0 < self.site_keep_fraction <= 1.0:
            fail("value_invalid", RequestRef("site_keep_fraction", str(self.site_keep_fraction)))
        if isinstance(self.contact_max_count, bool) or self.contact_max_count < 1:
            fail("value_invalid", RequestRef("contact_max_count", str(self.contact_max_count)), minimum=1)
        if not math.isfinite(self.contact_inter_fraction) or not 0.0 <= self.contact_inter_fraction <= 1.0:
            fail("value_invalid", RequestRef("contact_inter_fraction", str(self.contact_inter_fraction)))
        if isinstance(self.min_polymer_separation, bool) or self.min_polymer_separation < 0:
            fail("value_invalid", RequestRef("min_polymer_separation", str(self.min_polymer_separation)), minimum=0)
        if not math.isfinite(self.site_loss_weight) or self.site_loss_weight < 0.0:
            fail("value_invalid", RequestRef("site_loss_weight", str(self.site_loss_weight)))
        if not math.isfinite(self.contact_loss_weight) or self.contact_loss_weight < 0.0:
            fail("value_invalid", RequestRef("contact_loss_weight", str(self.contact_loss_weight)))


class OFoldAtomFeaturesConfig(Config):
    r"""
    Configure the reference atom feature layout.

    Attributes:
        element_vocab_size: Number of element categories.
        atom_name_vocab_size: Number of categories per atom-name character.
    """

    element_vocab_size: int = 128
    atom_name_vocab_size: int = 64

    def validate(self) -> None:
        super().validate()
        num_elements = len(ELEMENTS) - 1
        if self.element_vocab_size < num_elements:
            fail("value_invalid", RequestRef("element_vocab_size", str(self.element_vocab_size)), minimum=num_elements)
        if self.atom_name_vocab_size < 64:
            fail("value_invalid", RequestRef("atom_name_vocab_size", str(self.atom_name_vocab_size)), minimum=64)

    @property
    def size(self) -> int:
        r"""Width of reference availability, element, and four atom-name characters."""
        return 1 + self.element_vocab_size + 4 * self.atom_name_vocab_size


class OFoldConfig(Config):
    r"""
    Configure the [`OFoldModel`][ofold.model.OFoldModel] graph.

    Attributes:
        single_size: Width of the token representation.
        pair_size: Width of the pair representation.
        max_relative_residue: Largest unclipped residue or token offset.
        max_relative_chain: Largest unclipped symmetry-copy offset.
        num_recycles: Number of trunk passes, including the initial pass.
        moe: Optional mixture-of-experts configuration for OFold-Medium.
        diffusion_loop: Optional noise-conditioned token-refiner recycling configuration.
        interactions: Optional learned ``SITE`` and ``CONTACT`` trunk interaction conditioning configuration.
        atom_features: Reference atom feature layout.
        input_embeddings: Atom-to-token input embedding configuration.
        template: Optional family-local template graph.
        trunk: Pairformer trunk configuration.
        denoiser: Coordinate denoiser configuration.
        sampler: Reverse-diffusion sampler configuration.
        distogram: Distogram head configuration.
        confidence: Confidence head configuration.

    Examples:
        >>> from ofold.model import OFoldConfig
        >>> config = OFoldConfig(num_recycles=3)
        >>> config.num_recycles
        3
    """

    single_size: int = 384
    pair_size: int = 512
    max_relative_residue: int = 32
    max_relative_chain: int = 2
    num_recycles: int = 10
    moe: OFoldMoEConfig | None = None
    diffusion_loop: OFoldDiffusionLoopConfig | None = None
    interactions: OFoldInteractionConfig | None = None
    atom_features: OFoldAtomFeaturesConfig = OFoldAtomFeaturesConfig()
    input_embeddings: InputEmbeddingsConfig = InputEmbeddingsConfig()
    template: OFoldTemplateConfig | None = OFoldTemplateConfig()
    trunk: OFoldTrunkConfig = OFoldTrunkConfig()
    denoiser: DenoiserConfig = DenoiserConfig(
        num_token_encoder_blocks=24,
        num_token_encoder_attention_heads=16,
        atom_hidden_size=512,
        atom_pair_hidden_size=64,
        token_hidden_size=768,
        num_atom_encoder_blocks=3,
        num_atom_encoder_attention_heads=8,
        num_atom_decoder_blocks=3,
        num_atom_decoder_attention_heads=8,
    )
    sampler: SamplerConfig = SamplerConfig()
    distogram: DistogramConfig = DistogramConfig()
    confidence: OFoldConfidenceConfig = OFoldConfidenceConfig()

    @property
    def atom_feature_size(self) -> int:
        r"""Width of reference atom features."""
        return self.atom_features.size

    @property
    def relative_position_size(self) -> int:
        r"""Width of the residue, token, entity, and chain position features."""
        residue_size = 2 * (self.max_relative_residue + 1)
        chain_size = 2 * (self.max_relative_chain + 1)
        return 2 * residue_size + 1 + chain_size

    @property
    def token_feature_size(self) -> int:
        r"""Width of token identity, MSA profile, and deletion mean features."""
        return 2 * len(TOKENS) + 1

    @property
    def token_embedding_size(self) -> int:
        r"""Width of the atom encoding followed by token identity, MSA profile, and deletion mean."""
        return self.single_size + self.token_feature_size


class OFoldProcessorConfig(Config):
    r"""
    Configure OFold input processing.

    Attributes:
        atom_features: Reference atom feature layout.
        augment_reference_positions: Whether to randomly rotate and translate reference coordinates.
        max_msa_depth: Maximum number of input MSA rows, including the query.
        min_evidence_chain_length: Minimum chain length for MSA and template evidence.
        max_templates: Maximum number of templates per chain, from zero to four. Remaining slots are padded to four.
        template_distogram: Distance bins used for template features. ``None`` disables template preparation.
        interactions: Whether to prepare ``(B, N, N, 3)`` trunk interaction conditioning channels.
        seed: Seed used to embed missing reference conformers.
    """

    atom_features: OFoldAtomFeaturesConfig = OFoldAtomFeaturesConfig()
    augment_reference_positions: bool = True
    max_msa_depth: int = 16384
    min_evidence_chain_length: int = 5
    max_templates: int = OFoldTemplateConfig.num_template_slots
    template_distogram: OFoldTemplateDistogramConfig | None = OFoldTemplateDistogramConfig()
    interactions: bool = False
    seed: int = 1016
