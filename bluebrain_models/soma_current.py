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
def measure_soma_current(model, parameters):
    print(parameters)
    out = []
    for i, row in parameters.iterrows():
        # TODO: there is definitely a more efficient way to do this than loading the soma current over and over
        print(row)
        measured_cells = model.cells(row)
        sim_paths = model.simulations(row)
        current = model.simulations.read_soma_current(sim_paths)
        print(current)
        mean_current = current.groupby(terms.CELL_ID)[terms.SOMATIC_CURRENT].mean()
        measured_cells = list(set(mean_current.index).intersection(measured_cells))
        mean_current = mean_current.loc[measured_cells]
        print(mean_current)
        print(measured_cells)
        out.append(pd.DataFrame({
            **row, terms.SOMATIC_CURRENT: mean_current.values,
            terms.CELL_ID: mean_current.index})
        )

    return pd.concat(out).reset_index().set_index(terms.CELL_ID)





