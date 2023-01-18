"""Methods for calculating and analyzing orientation selectivity."""
import numpy as np
import pandas as pd


# pylint: disable=C0103
def firing_rates_to_OSI(firing_rates, rates_col, ori_col, osi_col, pool_cols=tuple()):
    """Calculate Orientation Selectivity Index.

    Arguments:
        firing_rates (DataFrame): mean firing rates for different orientations
            of drifting gratings.
        rates_col (string): column of firing_rates containing the firing rates
        ori_col (string): column of firing_rates containing the stimulus orientation
        pool_cols (tuple): any columns to average rates across, e.g. trial.

    other columns are grouped by
            (returning OSI for each unique value combination)

    Returns:
        DataFrame with an Orientation Selectivity Index for each unique value of
            other columns

    e.g. run for a dataframe with trials, cell_id, orientation and firing rate
        will return an OSI for each cell and each trial
    """
    outdata = []
    other_cols = [c for c in firing_rates if c not in (ori_col, rates_col) + tuple(pool_cols)]
    grouped_rates = firing_rates.groupby(other_cols)
    for other_values, data in grouped_rates:
        rates = data[rates_col]
        orientations = data[ori_col]
        osi = _calculate_osi(rates, orientations)
        if len(other_cols) == 1:
            outdata.append({other_cols[0]: other_values, osi_col: float(osi)})
        else:
            outdata.append(dict(zip(other_cols, other_values), **{osi_col: float(osi)}))
    return pd.DataFrame(outdata)


def _calculate_osi(rates, orientations):
    return np.abs(np.sum(rates * np.exp(2 * 1j * np.deg2rad(orientations))) / np.sum(rates))
