import numpy as np
import pandas as pd

# TODO: rework this for SONATA
def choose_subset_dir(nest_dir, name):
    return nest_dir / 'subsets' / name


def create_subset(nest_dir, cellids, name, exclude_edgepops=None):
    """Create a circuit subset of the circuit at nest_dir.
    
    Arguments:
       nest_dir: directory containing the full model
       cellids: DataFrame of 'pop' and 'node_id' for the nodes to include
       name: name to give this circuit subset
    """
    subset_dir, exists = _setup_subset_dir(nest_dir, cellids, name)
    if exists:
        return subset_dir
    _save_node_subset(nest_dir, cellids, subset_dir)
    _save_edge_subset(nest_dir, cellids, subset_dir, exclude=exclude_edgepops)
    (subset_dir / 'lgn').symlink_to(nest_dir / 'lgn', target_is_directory=True)
    return subset_dir

def _setup_subset_dir(nest_dir, cellids, name):
    subset_dir = choose_subset_dir(nest_dir, name)
    if subset_dir.exists():
        _check_subset_identical(cellids, subset_dir)
        return subset_dir, True
    subset_dir.mkdir(parents=True)
    cellids.to_csv(subset_dir / "_included_cells.csv", index=False)
    return subset_dir, False

def _check_subset_identical(cellids, subset_dir):
    if np.all(pd.read_csv(subset_dir / "_included_cells.csv") == cellids):
        return
    raise ValueError(f"Subset {name} already exists and differs from current verison.")


def _save_node_subset(nest_dir, cellids, subset_dir):
    groups = cellids.groupby('pop')['ids']
    for pop, ids in groups:
        nodes = pd.read_parquet(nest_dir / f'{pop}.parquet')
        nodes.loc[ids].to_parquet(subset_dir / f'{pop}.parquet')


def _save_edge_subset(nest_dir, cellids, subset_dir, exclude=None):
    groups = cellids.groupby('pop')['ids']
    if exclude is None:
        exclude = []
    for edgefile in nest_dir.glob("*__*.parquet"): # TODO: centralize this convention somewhere
        pre, post = edgefile.name.split("__")[:2]
        if (pre, post) in exclude:
            continue
        #if pre not in groups and post not in groups: # TODO: test for this scenario
        #    continue
        edges = pd.read_parquet(edgefile)
        edges[
            np.logical_and(
                np.isin(edges['@source_node'], groups.get_group(pre)),
                np.isin(edges['@target_node'], groups.get_group(post))
            )].to_parquet(subset_dir / edgefile.name)