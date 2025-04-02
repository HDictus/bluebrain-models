"""Retrieve synapses based on measurement parameters."""
from typing import Iterable, Tuple
import pandas as pd
import numpy as np
import bluepysnap as bp
from bluebrain_models.snap_utils import concat_populations
from bluebrain_models.parameter_utils import pre_post_params


# pylint: disable=too-few-public-methods
class SynapseFilter:
    """Retrieve synapsses based on measurement parameters."""

    def __init__(self, circuit_model):
        """Initialize.

        Arguments:
            circuit_model: the BBPCircuitModel this belongs to.
        """
        self._circuit_model = circuit_model
        # pylint: disable=protected-access
        self._circuit = self._circuit_model._circuit

    def __call__(self, parameters, properties=[]):
        """Retrieve synapses corresponding to parameters."""
        pre, post = pre_post_params(parameters)
        pre_ids, post_ids = self._circuit_model.cells(pre), self._circuit_model.cells(post)
        syns = self._edges(pre_ids, post_ids, properties)\
                    .reset_index()
        if len(syns) == 0:
            return pd.DataFrame(columns=['@source_node', '@target_node', 'population', 'edge_ids'])
        if len(syns.population.unique()) > 1:
            raise NotImplementedError(
                "SynapseFilter has not yet been equipped to handle queries "
                "which span multiple edge populations!"
                " If you need this functionality, please make a pull request.")
        if len(self._circuit_model.pairs.select_filters(parameters)) > 0:
            pairs = self._circuit_model.pairs(parameters)
            pairs_ids_only = [
                (pre[1], post[1]) for pre, post in pairs]
            tointersect = syns.set_index(['@source_node', '@target_node']).index
            syns = syns[tointersect.isin(pairs_ids_only)]
        return syns

    def _edges(
            self,
            pre: Iterable[Tuple[str, int]],
            post: Iterable[Tuple[str, int]],
            properties=[]
    ):
        """Get the edges for given pre and post cells."""
        if len(pre) == 0 or len(post) == 0:
            return pd.DataFrame(
                columns=["@source_node", "@target_node", "population", "edge_ids"]
            ).set_index(["population", "edge_ids"])
        if '@source_node' not in properties:
            properties += ['@source_node']
        if '@target_node' not in properties:
            properties += ['@target_node']
        src = bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in pre])
        tgt = bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in post])
        return concat_populations(
            self._circuit.edges.pathway_edges,
            src, tgt,
            properties=properties)


class NestSynapses(SynapseFilter):
    
    def __init__(self, circuit_model, nest_files):
        super().__init__(circuit_model)
        dfs = []
        for nest_file in nest_files:
            df = pd.read_parquet(nest_file)
            prepop, postpop = nest_file.name.split("__")[:2]
            df['source_population'] = prepop
            df['target_population'] = postpop
            df = df.sort_values(['target_population', '@target_node', 'source_population', '@source_node'])
            df['edge_ids'] = np.arange(len(df))
            dfs.append(df.set_index(['target_population', '@target_node', 'source_population', '@source_node']))
        self.connections = pd.concat(dfs).rename(columns={'weight': 'conductance'})
        
    def _edges(self, pre, post, properties):
        zipped = [tgt + src for tgt, src in zip(pre, post)]
        if len(zipped) == 0:
            return self.connections.iloc[:0]
        idx = pd.MultiIndex.from_tuples(zipped)
        idx = idx.intersection(self.connections.index)
        return self.connections.loc[idx]