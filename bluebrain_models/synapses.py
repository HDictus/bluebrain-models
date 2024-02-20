"""Retrieve synapses based on measurement parameters."""
from typing import Iterable, Tuple
import pandas as pd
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

    def __call__(self, parameters, properties=None):
        """Retrieve synapses corresponding to parameters."""
        pre, post = pre_post_params(parameters)
        pre_ids, post_ids = self._circuit_model.cells(pre), self._circuit_model.cells(post)
        syns = self._edges(pre_ids, post_ids, properties)\
                   .reset_index().set_index(['@source_node', '@target_node'])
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
            syns = syns[syns.index.isin(pairs_ids_only)]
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

        src = bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in pre])
        tgt = bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in post])
        return concat_populations(
            self._circuit.edges.pathway_edges,
            src, tgt,
            properties=properties + ['@source_node', '@target_node'])

