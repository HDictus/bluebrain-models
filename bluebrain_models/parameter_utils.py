"""Tools for reading and manipulating parameters."""
import pandas as pd
from analysis_neuro import terminology as terms


class ParameterWarning(Warning):
    """Warning for parameters."""


def _extract_prefixed(data, prefix):
    """Get columns of a series which are prefixed with prefix."""
    deprefixed = {
        col.split(prefix)[1]: data[col] for col in data.keys() if col.startswith(prefix)
    }
    if isinstance(data, pd.DataFrame):
        return pd.DataFrame(deprefixed)
    return pd.Series(deprefixed)


def pre_post_params(parameters: pd.Series):
    """Extract the parameters referring to the pre and postsynaptic populations.

    Arguments:
       parameters: a Series of <parameter: value> describing a pathway

    Returns:
       pre_params, post_params : Series of parameters for the pre and post synaptic
           populations respectively
    """
    common_params = [
        col
        for col in parameters.keys()
        if not (col.startswith(terms.PRESYNAPTIC) or col.startswith(terms.POSTSYNAPTIC))
    ]

    pre_params = _extract_prefixed(parameters, terms.PRESYNAPTIC)
    post_params = _extract_prefixed(parameters, terms.POSTSYNAPTIC)
    for column in common_params:
        pre_params[column] = parameters[column]
        post_params[column] = parameters[column]
    return pre_params, post_params


def update_intersect_existing(prev: dict, new: dict) -> dict:
    """Update a dict, using the intersection of the values where an entry already exists.

    Arguments:
        prev: previous dict
        new: dict of new values to update

    Returns:
        a dict with all the entries in prev and new. Whenever an entry is in both prev
        and new, the intersection of their values is the output value.
        String and number values will be converted to solitary lists as necessary.
    """
    out = {k: v for k, v in prev.items() if k not in new}
    for key, new_value in new.items():
        if key in prev:
            previous_value = prev[key]
            if not isinstance(prev[key], list):
                previous_value = [previous_value]
            if not isinstance(new_value, list):
                new_value = [new_value]
            new_value = list(set(previous_value).intersection(set(new_value)))
        out[key] = new_value

    return out
