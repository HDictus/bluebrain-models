"""Validation and model lists of visual cortex."""
import pandas as pd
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
    #"/home/dictus/bluebrain-models/tests/integration/sparse_model/circuit_config.json",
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

siegle_orig = analyses.siegle_osi_tf4_2021
siegle_osi_2019 = siegle_orig.with_fields(
    observations=siegle_orig.observations.etl.q({terms.REGION: ['VISp', 'LGd']}),#.drop(columns=[terms.STIM_ORIENTATION]),
)
siegle_osi_2019.__name__ = siegle_orig.__name__
#ji_relative = analyses.ji_relative_2016.with_fields(plotter=big_boxplot)
#ji_relative.__name__  = analyses.ji_relative_2016.__name__
modified = analyses.campagnola_connprob_2022.observations.etl.q(
        {terms.REGION: 'VISp'}
)
# our model does not support excitatory sub-types
#  analyze the exc cells as a whole
#  this may introduce a sampling bias

obs = analyses.campagnola_connprob_2022.observations

# TODO: change this in analysis-neuro
obs = obs[obs[terms.REGION] == 'VISp']
parcols = [
    terms.REGION,
    terms.PRESYNAPTIC + terms.GENE_EXPRESSION,
    terms.POSTSYNAPTIC + terms.GENE_EXPRESSION,
    terms.PRESYNAPTIC + terms.SYNAPSE_CLASS,
    terms.POSTSYNAPTIC + terms.SYNAPSE_CLASS,
    terms.PRESYNAPTIC + terms.LAYER,
    terms.POSTSYNAPTIC + terms.LAYER,
    terms.MIN + terms.HORIZONTAL + terms.INTERSOMATIC_DISTANCE,
    terms.MAX + terms.HORIZONTAL + terms.INTERSOMATIC_DISTANCE
]
obs = obs[parcols + [terms.CONNECTION_PROBABILITY, terms.SAMPLE_SIZE, terms.DATASET]]
inhtypes = ['Sst', 'Lamp5', 'Vip', 'Pvalb']
pre_exc = obs[terms.PRESYNAPTIC + terms.SYNAPSE_CLASS] == 'EXC'
post_exc = obs[terms.POSTSYNAPTIC + terms.SYNAPSE_CLASS] == 'EXC'
obs[terms.PRESYNAPTIC + terms.GENE_EXPRESSION][pre_exc] = 'EXC'
obs[terms.POSTSYNAPTIC + terms.GENE_EXPRESSION][post_exc] = 'EXC'

out = []
grped = obs.groupby(parcols)
for grp, data in grped:
    totsize = data[terms.SAMPLE_SIZE].sum()
    weighted_connprob = data[terms.CONNECTION_PROBABILITY] * data[terms.SAMPLE_SIZE]
    out.append({
        **data.iloc[0],
        terms.CONNECTION_PROBABILITY: weighted_connprob.sum() / totsize,
        terms.SAMPLE_SIZE: totsize
        })
obs = pd.DataFrame(out)
obs[terms.COLUMN_RADIUS] = 300

def box_per_pway(data, dependent, independent, compare):
    figs = {}
    for pway, pway_data in data.groupby([i for i in independent if i.startswith(terms.PRESYNAPTIC) or i.startswith(terms.POSTSYNAPTIC)]):
        figs[str(pway)] = plt.figure()
        sns.barplot(
            x=pway_data[terms.MIN + terms.HORIZONTAL + terms.INTERSOMATIC_DISTANCE],
            y=pway_data[dependent],
            hue=pway_data[compare]
        )
    return figs

campagnola_connprob = analyses.campagnola_connprob_2022.with_fields(
    observations=obs,
    plotter=box_per_pway,
    #stats=None,
    #verdict=None,
)
campagnola_connprob.__name__ = analyses.campagnola_connprob_2022.__name__
spont = analyses.siegle_spontaneous_2021.with_fields(
    observations=analyses.siegle_spontaneous_2021.observations.etl.q({terms.REGION: 'VISp'}),
    plotter=analyses.ma_spontaneous_2010.plotter
)
spont.__name__ = analyses.siegle_spontaneous_2021.__name__

# TODO: big stupid problem
lee_connprob_2016 = analyses.lee_connprob_2016.with_fields(observations=analyses.lee_connprob_2016.observations.assign(**{terms.COLUMN_RADIUS: 150}))
lee_connprob_2016.__name__ = analyses.lee_connprob_2016.__name__
cossell_connprob_corr_2015 = analyses.cossell_connprob_corr_2015.with_fields(
    observations=analyses.cossell_connprob_corr_2015.observations.assign(**{terms.COLUMN_RADIUS: 150})
)
cossell_connprob_corr_2015.__name__ = analyses.cossell_connprob_corr_2015.__name__

validations = [
    #siegle_osi_2019,
    spont,
    analyses.schneider_mizell_connprob_2024,        
    #analyses.schneider_mizell_synconn_2024,
    analyses.ma_spontaneous_2010,
    #analyses.schuz_density_1989,
    analyses.jiang_connprob_2015,
    #analyses.jiang_intersomatic_2015,
    analyses.ji_innervation_2016,
    #analyses.lien_fraction_excitation_2018,
    #analyses.lien_thalamocortical_current_2013,
    analyses.ji_relative_2016,
    #analyses.cossell_correlation_psp_2015,
    #analyses.cossell_response_correlation_2015,
    #analyses.lee_connprob_2016,
    #analyses.cossell_connprob_corr_2015,
    lee_connprob_2016,
    cossell_connprob_corr_2015,
    #campagnola_connprob,
]

