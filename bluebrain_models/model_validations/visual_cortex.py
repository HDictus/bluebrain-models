"""Validation and model lists of visual cortex."""
import seaborn as sns
import matplotlib.pyplot as plt
from analysis_neuro import analyses, terms

from bluebrain_models import BBPCircuit
#visp_neuron = BBPCircuit(
#    "/work/lnmc/visual_cortex/VISp/sonata/circuit_config_thal.json",
#    "VISp2024-NEURON",
#    simulator="NEURON"
#)
visp_nest = BBPCircuit(
    "/work/lnmc/visual_cortex/VISp/nest-rewired/synapse-calibration/ephys_sorted/exp_rheobase/fully_calibrated/circuit_config.json",
    "VISp2024-NEST",
    simulator='NEST'
)
models = [
    visp_nest,
    #visp_neuron,
]
for model in models:
    model.__name__ = model.label

def big_boxplot(x, y, hue):
    f, a = plt.subplots(figsize=(20, 10))
    if len(x) == 0:
        return a
    return sns.boxplot(x=x, y=y, hue=hue, ax=a, showfliers=False)

siegle_orig = analyses.siegle_osi_2019
siegle_osi_2019 = siegle_orig.with_fields(
    observations=siegle_orig.observations.etl.q({terms.REGION: ['VISp', 'LGd']}),#.drop(columns=[terms.STIM_ORIENTATION]),
    plotter=big_boxplot)
siegle_osi_2019.__name__ = siegle_orig.__name__
#ji_relative = analyses.ji_relative_2016.with_fields(plotter=big_boxplot)
#ji_relative.__name__  = analyses.ji_relative_2016.__name__
modified = analyses.campagnola_connprob_2022.observations.etl.q(
        {terms.REGION: 'VISp'}
)
# our model does not support excitatory sub-types
#  analyze the exc cells as a whole
#  this may introduce a sampling bias
modified.loc[
    modified[terms.PRESYNAPTIC + terms.SYNAPSE_CLASS] == 'EXC', 
    terms.PRESYNAPTIC + terms.GENE_EXPRESSION] = 'EXC'
modified.loc[
    modified[terms.POSTSYNAPTIC + terms.SYNAPSE_CLASS] == 'EXC', 
    terms.POSTSYNAPTIC + terms.GENE_EXPRESSION] = 'EXC'

campagnola_connprob = analyses.campagnola_connprob_2022.with_fields(
    observations=modified
)
campagnola_connprob.__name__ = analyses.campagnola_connprob_2022.__name__
spont = analyses.siegle_spontaneous_2019.with_fields(observations=analyses.siegle_spontaneous_2019.observations.etl.q({terms.REGION: 'VISp'}))
spont.__name__ = analyses.siegle_spontaneous_2019.__name__
validations = [
    siegle_osi_2019,
    spont,
    analyses.schneider_mizell_connprob_2024,        
    analyses.schneider_mizell_synconn_2024,
    analyses.ma_spontaneous_2010,
    analyses.schuz_density_1989,
    analyses.jiang_connprob_2015,
    analyses.jiang_intersomatic_2015,
    analyses.ji_innervation_2016,
    analyses.lien_fraction_excitation_2018,
    analyses.lien_thalamocortical_current_2013,
    analyses.ji_relative_2016,
    analyses.cossell_correlation_psp_2015,
    analyses.cossell_response_correlation_2015,
    analyses.lee_connprob_2016,
    analyses.cossell_connprob_corr_2015,
    campagnola_connprob,
]

