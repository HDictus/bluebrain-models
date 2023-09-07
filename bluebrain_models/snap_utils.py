"""Tools for working with bluepysnap."""
import pandas as pd


def concat_populations(get_generator):
    """Concatenate node/edge populations returned from a .get method.

    bluepysnap.Circuit.nodes.get returns a generator of population_name, dataframe
    This concatenates those dataframes together so that they can be treated as one
    group.
    """

    return pd.concat([
        df for _, df in get_generator
    ])
