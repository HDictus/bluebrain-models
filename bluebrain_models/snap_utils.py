import pandas as pd


def concat_populations(get_generator):
    return pd.concat([
        df for _, df in get_generator
    ])
