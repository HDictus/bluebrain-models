"""Validation and model lists of visual cortex."""
from analysis_neuro import analyses

from bluebrain_models import BBPCircuit

models = [
    BBPCircuit(
        "/work/lnmc/visual_cortex/VISp/sonata/circuit_config.json",
        "VISp2024-NEURON",
    )
]


validations = [
    analyses.schuz_density_1989,
    analyses.jiang_connprob_2015,
    analyses.jiang_intersomatic_2015,
    analyses.siegle_osi_2019,
]
