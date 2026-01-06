"""Tools for reading and manipulating parameters."""
import pandas as pd
from analysis_neuro import terminology as terms
from analysis_neuro.measurements import pre_post_params


class ParameterWarning(Warning):
    """Warning for parameters."""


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
