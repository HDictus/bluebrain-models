"""Tools for working with bluepysnap."""
import pandas as pd


def concat_populations(method, *args, properties, dropna=True, **kwargs):
    """Concatenate node/edge populations returned from a .get method.

    bluepysnap.Circuit.nodes.get returns a generator of population_name, dataframe
    This concatenates those dataframes together so that they can be treated as one
    group.

    Arguments:
        method: bluepysnap method to use (e.g. node.get, edges.pathway_edges)
        args: arguments to pass to the method
        properties: the properties argument to the method (required kwarg)
        **kwargs: any keyword arguments to pass to the method
        dropna: if True (default), Any populations for which any of the columns
            in the other dataframes is either NaN or absent will be excluded from
            the concatenation
    """
    generated = list(method(*args, properties=properties, **kwargs))
    if len(generated) == 0:
        return pd.DataFrame(columns=properties)
    if dropna:
        must_have_cols = list({col for _, df in generated for col in df.columns})
    else:
        must_have_cols = []
    return pd.concat([
        df for _, df in generated if all(col in df for col in must_have_cols)
    ])
