"""Validation and model lists of visual cortex."""
import seaborn as sns
import matplotlib.pyplot as plt
from analysis_neuro import analyses, terms

from bluebrain_models import BBPCircuit
visp_neuron = BBPCircuit(
    "/work/lnmc/visual_cortex/VISp/sonata/circuit_config_thal.json",
    "VISp2024-NEURON",
    simulator="NEURON"
)
models = [
    #visp_neuron,
    BBPCircuit(
        "/work/lnmc/visual_cortex/VISp/sonata/circuit_config.json",
        "VISp2024-NEST",
        simulator="NEST"
    )
]

def big_boxplot(x, y, hue):
    f, a = plt.subplots(figsize=(20, 10))
    return sns.boxplot(x=x, y=y, hue=hue, ax=a, showfliers=False)

siegle_orig = analyses.siegle_osi_2019
siegle_osi_2019 = siegle_orig.with_fields(
    observations=siegle_orig.observations.etl.q({terms.REGION: ['VISp', 'LGd']}),
    plotter=big_boxplot)
siegle_osi_2019.__name__ = siegle_orig.__name__
validations = [
    analyses.schuz_density_1989,
    analyses.jiang_connprob_2015,
    #analyses.jiang_intersomatic_2015,
    # TODO: WTF siegle_osi_2019,
    analyses.ji_innervation_2016,
    analyses.ji_relative_2016,
    analyses.lien_fraction_excitation_2018,
    analyses.lien_thalamocortical_current_2013,
    #analyses.cossell_correlation_psp_2015,
    analyses.cossell_response_correlation_2015,
    analyses.lee_connprob_2016,
    analyses.cossell_connprob_corr_2015
]
