"""Validation and model lists of visual cortex."""

from analysis_neuro import analyses

from bluebrain_models import BBPCircuit

models = [
    BBPCircuit(
        "/gpfs/bbp.cscs.ch/project/proj148/scratch/V1/sonata/circuit_config.json",
        "VISp2022",
    ),
    BBPCircuit(
        "/gpfs/bbp.cscs.ch/project/proj148/scratch/circuits/20230329/sonata/circuit_config.json",
        "VISp2023",
    ),

]


validations = [
    analyses.schuz_density_1989,
    analyses.jiang_connprob_2015,
    analyses.jiang_intersomatic_2015,
    analyses.siegle_osi_2019,
    analyses.mtype_to_mtype_connectivity
]
