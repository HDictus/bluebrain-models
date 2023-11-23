"""Validation and model lists of visual cortex."""

from analysis_neuro import analyses

from bluebrain_models import BBPCircuit

models = [

    BBPCircuit(
        "/gpfs/bbp.cscs.ch/project/proj148/scratch/circuits/20230329/sonata/circuit_config.json",
        "VISp2023",
    ),
    BBPCircuit("/gpfs/bbp.cscs.ch/project/proj83/home/dictus/OVERSAMPLING1.3/circuit_config.json",
               label="Standin",
               stand_in_regions={"VISp": "S1HL"})
]


validations = [
    analyses.schuz_density_1989,
    analyses.jiang_connprob_2015,
    analyses.jiang_intersomatic_2015,
    analyses.siegle_osi_2019,
    analyses.mtype_to_mtype_connectivity,
]
