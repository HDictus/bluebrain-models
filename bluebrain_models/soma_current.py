import numpy as np
from analysis_neuro import terms


# TODO: moment-to-moment current is handy, how should I do this
#   it is really mean soma current we are looking for. But then what about mean soma current?
#   it's terms.TEMPORAL_MEAN, distinct from MEAN which is SUBJECTS_MEAN
def measure_soma_current(model, parameters):
    # TODO: could there be a better way to specify this?
    # this function would be better titled: measure thalamocortical input current
    silenced_params = [col for col in parameters if col.startswith(terms.SILENCED)]
    if len(silenced_params) != 1 or (parameters[terms.SILENCED + terms.REGION] != 'VISp').any():
        raise NotImplementedError(
            "When measuring voltage clamp at the moment we use all cells, which only makes sense if the cells in question are silenced."
            "This would not be appropriate for this experiment, so you will need to update the implementation."
        )
    # TODO: specifics that will not generalize. How do?
    cells = model.cells({terms.COLUMN_RADIUS: 75, terms.REGION: 'VISp'})
    cells += model.cells({terms.REGION: 'LGd'})

    model.create_subset(cells, "TC_column", exclude_edgepops=('VISp', 'VISp'))
    out = []
    for i, row in parameters.iterrows():
        measured_cells = model.cells(row)
        sim_paths = model.simulations(row)
        stimulus_start = 500  # TODO: should be loaded from the simulation somehow
        current = model.simulations.read_soma_current(sim_paths)
        mean_current = current[current['time'] > stimulus_start].groupby('node_ids')['I'].mean()
        out.append(pd.DataFrame({
            **row, terms.SOMATIC_CURRENT: mean_current.values,
            terms.CELL_ID: mean_current.index})
        )

    return pd.concat(out).reset_index()
        




