"""Retrieve synapses based on measurement parameters."""
from typing import Iterable, Tuple
import pandas as pd
import bluepysnap as bp
from bluebrain_models.parameter_utils import pre_post_params


class SynapseFilter:
    """Retrieve synapsses based on measurement parameters."""

    def __init__(self, circuit_model):
        self._circuit_model = circuit_model
        # pylint: disable=protected-access
        self._circuit = self._circuit_model._circuit

    def __call__(self, parameters):
        pre, post = pre_post_params(parameters)
        pre_ids, post_ids = self._circuit_model.cells(pre), self._circuit_model.cells(post)
        syns = self._edges(pre_ids, post_ids).set_index(['@source_node', '@target_node'])
        # TODO: probably cleaner to reference the pairs directly
        if len(self._circuit_model.pairs.select_filters(parameters)) > 0:
            pairs = self._circuit_model.pairs(parameters)
            # TODO: this may not work when multiple edge populations
            pairs_ids_only = [
                (pre[1], post[1]) for pre, post in pairs]
            syns = syns.index.isin(pairs_ids_only)
        return syns

    def _edges(
            self,
            pre: Iterable[Tuple[str, int]],
            post: Iterable[Tuple[str, int]]
    ):
        """Get the edges for given pre and post cells."""
        if len(pre) == 0 or len(post) == 0:
            return pd.DataFrame(
                columns=["@source_node", "@target_node", "population", "edge_ids"]
            ).set_index(["population", "edge_ids"])

        src = bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in pre])
        tgt = bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in post])
        edge_ids = self._circuit.edges.pathway_edges(
            source=src, target=tgt, properties=["@source_node", "@target_node"]
        )
        return edge_ids
