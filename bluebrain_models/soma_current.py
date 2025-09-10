import numpy as np
import pandas as pd
import warnings
from analysis_neuro import terms, Assumption


# TODO: moment-to-moment current is handy, how should I do this
#   it is really mean soma current we are looking for. But then what about mean soma current?
#   it's terms.TEMPORAL_MEAN, distinct from MEAN which is SUBJECTS_MEAN
# I should have a method: pathway_mean_current that measures pathway current from 
#  current at soma: measure current at compartment soma with active connections only along given pathway
#  just requires the current measurement to accept compartment and pre/post synaptic cells
def soma_current(model, parameters):
    print(parameters)
    out = []
    for i, row in parameters.iterrows():
        # TODO: there is definitely a more efficient way to do this than loading the soma current over and over
        sim_paths = model.simulations(row)
        measured_cells = model.cells(row)
        current = model.simulations.read_soma_current(sim_paths).etl.q({terms.CELL_ID: [tuple(n) for n in measured_cells]})
        yield row, current


def measure_soma_current(model, parameters):
    out = []
    for row, current in soma_current(model, parameters):
        mean_current = current.groupby(terms.CELL_ID)[terms.SOMATIC_CURRENT].mean()
        out.append(pd.DataFrame({
            **row, terms.SOMATIC_CURRENT: mean_current.values,
            terms.CELL_ID: mean_current.index}).sort_values(terms.CELL_ID)
        )

    return pd.concat(out).reset_index(drop=True)





