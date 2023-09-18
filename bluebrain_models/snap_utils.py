"""Tools for working with bluepysnap."""
import pandas as pd


def concat_populations(generator, dropna=True):
    """Concatenate node/edge populations returned from a .get method.

    bluepysnap.Circuit.nodes.get returns a generator of population_name, dataframe
    This concatenates those dataframes together so that they can be treated as one
    group.

    Arguments:
        generator: iterable of (population_name, dataframe)
        dropna: if True (default), Any populations for which any of the columns
            in the other dataframes is either NaN or absent will be excluded from
            the concatenation
    """
    generated = list(generator)
    if dropna:
        must_have_cols = list({col for _, df in generated for col in df.columns})
    else:
        must_have_cols = []
    return pd.concat([
        df for _, df in generated if all(col in df for col in must_have_cols)
    ])
