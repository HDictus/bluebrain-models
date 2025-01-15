"""Validation and model lists of visual cortex."""
from analysis_neuro import analyses

from bluebrain_models import BBPCircuit

models = [
    BBPCircuit(
        "/run/user/1000/gvfs/smb-share:server=sv-nas1.rcp.epfl.ch,share=lnmc/BBP/students/dictus/VISp/sonata/circuit_config.json",
        "VISp2023",
    )
]


validations = [
    analyses.schuz_density_1989,
    analyses.jiang_connprob_2015,
    analyses.jiang_intersomatic_2015,
    analyses.siegle_osi_2019,
]
