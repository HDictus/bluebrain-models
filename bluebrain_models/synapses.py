"""Retrieve synapses based on measurement parameters."""
from typing import Iterable, Tuple
import pandas as pd
import numpy as np
from lazy import lazy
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
        return self._filter(self._edges, parameters, properties)

    def _filter(self, method, parameters, properties=[]):
        if len(properties) and 'conductance' in properties:
            firstpop = self._circuit.edges[self._circuit.edges.population_names[0]]
            # TODO: can be a more general translator
            if 'conductance' not in firstpop.property_names:
                for i, v in enumerate(properties):
                    if v == 'conductance':
                        properties[i] = 'weight'
        pre, post = pre_post_params(parameters)
        pre_ids, post_ids = self._circuit_model.cells(pre), self._circuit_model.cells(post)
        syns = self._edges(pre_ids, post_ids, properties)\
                    .reset_index()
        if len(syns) == 0:
            return pd.DataFrame(columns=['@source_node', '@target_node', 'population', 'edge_ids'] + properties)
        if len(syns.population.unique()) > 1:
            raise NotImplementedError(
                "SynapseFilter has not yet been equipped to handle queries "
                "which span multiple edge populations!"
                " If you need this functionality, please make a pull request.")
        if len(self._circuit_model.pairs.select_filters(parameters)) > 0:
            pairs = self._circuit_model.pairs(parameters)
            pairs_ids_only = [
                (pre[1], post[1]) for pre, post in pairs
            ]
            tointersect = syns.set_index(['@source_node', '@target_node']).index
            syns = syns[tointersect.isin(pairs_ids_only)]
        if 'weight' in syns.columns:
            syns = syns.rename(columns={'weight': 'conductance'})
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


    def connections(self, params: pd.Series, properties=[]):
        synapses = self(params, properties=properties)
        if 'nsyn' not in synapses:
            synapses['nsyn'] = 1
        return synapses.reset_index().groupby(
            ['@source_node', '@target_node'])['nsyn'].sum()

