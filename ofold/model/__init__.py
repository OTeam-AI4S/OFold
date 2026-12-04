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

r"""OFold model contracts and public architecture."""

from __future__ import annotations

from importlib import import_module

from .base import Model, PreparationSpec, Processor

__all__ = [
    "Model",
    "PreparationSpec",
    "Processor",
    "OFoldAtomFeaturesConfig",
    "OFoldChiralAtomPotential",
    "OFoldChiralAtomTerm",
    "OFoldConfidenceConfig",
    "OFoldConfig",
    "OFoldDiffusionLoopConfig",
    "OFoldDistanceRestraintPotential",
    "OFoldDistanceRestraintTerm",
    "OFoldExperimentalTorsionPotential",
    "OFoldExperimentalTorsionTerm",
    "OFoldExponentialInterpolation",
    "OFoldInput",
    "OFoldInterchainBondPotential",
    "OFoldInterchainBondTerm",
    "OFoldInteractionConfig",
    "OFoldLinearBondPotential",
    "OFoldLinearBondTerm",
    "OFoldMoEConfig",
    "OFoldModel",
    "OFoldMsaRowGateConfig",
    "OFoldOutput",
    "OFoldPairwiseDistancePotential",
    "OFoldPairwiseDistanceTerm",
    "OFoldPipeline",
    "OFoldPipelineInput",
    "OFoldPlanarImproperPotential",
    "OFoldPlanarImproperTerm",
    "OFoldProcessor",
    "OFoldProcessorConfig",
    "OFoldSamplingOutput",
    "OFoldStereobondPotential",
    "OFoldStereobondTerm",
    "OFoldStructureTarget",
    "OFoldTemplateConfig",
    "OFoldTemplateDistogramConfig",
    "OFoldTemplateFeatures",
    "OFoldTfgFeatures",
    "OFoldTfgGuidance",
    "OFoldTfgPotential",
    "OFoldTrunkConfig",
    "OFoldTrunkOutput",
    "OFoldVinaStericPotential",
    "OFoldVinaStericTerm",
    "ofold_confidence_summary",
    "ofold_contact_probability",
    "INTERACTION_CHANNELS",
    "INTERACTION_MODES",
    "InteractionConstraintReport",
    "InteractionConstraints",
    "InteractionObligationEvaluation",
    "ResolvedContactObligation",
    "ResolvedInteractions",
    "ResolvedSiteObligation",
    "SiteConstraint",
    "TokenContactConstraint",
    "empty_interaction_pair",
    "evaluate_interaction_constraints",
    "interaction_losses",
    "load_interaction_constraints",
    "resolve_interaction_constraints",
    "sample_evaluation_interactions",
    "sample_training_interactions",
]

_EXPORTS = {
    "OFoldAtomFeaturesConfig": (".config", "OFoldAtomFeaturesConfig"),
    "OFoldConfidenceConfig": (".config", "OFoldConfidenceConfig"),
    "OFoldConfig": (".config", "OFoldConfig"),
    "OFoldDiffusionLoopConfig": (".config", "OFoldDiffusionLoopConfig"),
    "OFoldInteractionConfig": (".config", "OFoldInteractionConfig"),
    "OFoldMoEConfig": (".config", "OFoldMoEConfig"),
    "OFoldMsaRowGateConfig": (".config", "OFoldMsaRowGateConfig"),
    "OFoldProcessorConfig": (".config", "OFoldProcessorConfig"),
    "OFoldTemplateConfig": (".config", "OFoldTemplateConfig"),
    "OFoldTemplateDistogramConfig": (".config", "OFoldTemplateDistogramConfig"),
    "OFoldTrunkConfig": (".config", "OFoldTrunkConfig"),
    "OFoldChiralAtomPotential": (".model", "OFoldChiralAtomPotential"),
    "OFoldChiralAtomTerm": (".model", "OFoldChiralAtomTerm"),
    "OFoldDistanceRestraintPotential": (".model", "OFoldDistanceRestraintPotential"),
    "OFoldDistanceRestraintTerm": (".model", "OFoldDistanceRestraintTerm"),
    "OFoldExperimentalTorsionPotential": (".model", "OFoldExperimentalTorsionPotential"),
    "OFoldExperimentalTorsionTerm": (".model", "OFoldExperimentalTorsionTerm"),
    "OFoldExponentialInterpolation": (".model", "OFoldExponentialInterpolation"),
    "OFoldInput": (".model", "OFoldInput"),
    "OFoldInterchainBondPotential": (".model", "OFoldInterchainBondPotential"),
    "OFoldInterchainBondTerm": (".model", "OFoldInterchainBondTerm"),
    "OFoldLinearBondPotential": (".model", "OFoldLinearBondPotential"),
    "OFoldLinearBondTerm": (".model", "OFoldLinearBondTerm"),
    "OFoldModel": (".model", "OFoldModel"),
    "OFoldOutput": (".model", "OFoldOutput"),
    "OFoldPairwiseDistancePotential": (".model", "OFoldPairwiseDistancePotential"),
    "OFoldPairwiseDistanceTerm": (".model", "OFoldPairwiseDistanceTerm"),
    "OFoldPlanarImproperPotential": (".model", "OFoldPlanarImproperPotential"),
    "OFoldPlanarImproperTerm": (".model", "OFoldPlanarImproperTerm"),
    "OFoldSamplingOutput": (".model", "OFoldSamplingOutput"),
    "OFoldStereobondPotential": (".model", "OFoldStereobondPotential"),
    "OFoldStereobondTerm": (".model", "OFoldStereobondTerm"),
    "OFoldStructureTarget": (".model", "OFoldStructureTarget"),
    "OFoldTemplateFeatures": (".model", "OFoldTemplateFeatures"),
    "OFoldTfgFeatures": (".model", "OFoldTfgFeatures"),
    "OFoldTfgGuidance": (".model", "OFoldTfgGuidance"),
    "OFoldTfgPotential": (".model", "OFoldTfgPotential"),
    "OFoldTrunkOutput": (".model", "OFoldTrunkOutput"),
    "OFoldVinaStericPotential": (".model", "OFoldVinaStericPotential"),
    "OFoldVinaStericTerm": (".model", "OFoldVinaStericTerm"),
    "ofold_confidence_summary": (".model", "ofold_confidence_summary"),
    "ofold_contact_probability": (".model", "ofold_contact_probability"),
    "OFoldPipeline": (".pipeline", "OFoldPipeline"),
    "OFoldPipelineInput": (".pipeline", "OFoldPipelineInput"),
    "OFoldProcessor": (".processor", "OFoldProcessor"),
    "INTERACTION_CHANNELS": (".interactions", "INTERACTION_CHANNELS"),
    "INTERACTION_MODES": (".interactions", "INTERACTION_MODES"),
    "InteractionConstraintReport": (".interactions", "InteractionConstraintReport"),
    "InteractionConstraints": (".interactions", "InteractionConstraints"),
    "InteractionObligationEvaluation": (".interactions", "InteractionObligationEvaluation"),
    "ResolvedContactObligation": (".interactions", "ResolvedContactObligation"),
    "ResolvedInteractions": (".interactions", "ResolvedInteractions"),
    "ResolvedSiteObligation": (".interactions", "ResolvedSiteObligation"),
    "SiteConstraint": (".interactions", "SiteConstraint"),
    "TokenContactConstraint": (".interactions", "TokenContactConstraint"),
    "empty_interaction_pair": (".interactions", "empty_interaction_pair"),
    "evaluate_interaction_constraints": (".interactions", "evaluate_interaction_constraints"),
    "interaction_losses": (".interactions", "interaction_losses"),
    "load_interaction_constraints": (".interactions", "load_interaction_constraints"),
    "resolve_interaction_constraints": (".interactions", "resolve_interaction_constraints"),
    "sample_evaluation_interactions": (".interactions", "sample_evaluation_interactions"),
    "sample_training_interactions": (".interactions", "sample_training_interactions"),
}


def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
