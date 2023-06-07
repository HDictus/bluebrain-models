"""Methods for models of brain circuits."""
from itertools import product
from typing import Iterable, List, Tuple

import bluepysnap as bp
import numpy as np
import pandas as pd
from analysis_neuro import terms

from bluebrain_models.parameter_utils import pre_post_params


class CellPairFilter:
    """Filters pairs of cells according to measurement parameters."""

    def __init__(self, circuit_model):
        """Initialize.

        Arguments:
            circuit_model: the BBPCircuitModel this belongs to.
        """
        self._filters = {
            terms.MAX + terms.INTERSOMATIC_DISTANCE: self._intersomatic_distance_filter,
            terms.MIN + terms.INTERSOMATIC_DISTANCE: self._intersomatic_distance_filter,
        }
        self._circuit_model = circuit_model

    def select_filters(self, parameters: dict):
        """Determine filter functions to run for given parameters."""
        return {
            filter for term, filter in self._filters.items() if term in parameters.keys()
        }

    def __call__(self, parameters: dict):
        """Retrieve the pairs of cell ids corresponding to parameters."""
        pre, post = pre_post_params(parameters)
        pre_ids, post_ids = self._circuit_model.cells(pre), self._circuit_model.cells(post)
        selected_filters = self.select_filters(parameters)
        pairs = (
            (pre_cell_id, post_cell_id)
            for pre_cell_id, post_cell_id in product(pre_ids, post_ids)
            if pre_cell_id != post_cell_id
        )
        for edge_filter in selected_filters:
            pairs = edge_filter(pairs, parameters)
        return list(pairs)

    def _intersomatic_distance_filter(
        self,
        cell_id_pairs: List[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]],
        parameters: pd.Series,
    ) -> Iterable[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]]:
        """Get cells with certain intersomatic distance."""
        cell_id_pairs = list(cell_id_pairs)

        # pylint: disable=protected-access
        distances = self._circuit_model._get_intersomatic_distance(cell_id_pairs)

        if (
            terms.MIN + terms.INTERSOMATIC_DISTANCE in parameters
            and terms.MAX + terms.INTERSOMATIC_DISTANCE in parameters
        ):

            def comparator(distance: float):
                return np.logical_and(
                    parameters[terms.MIN + terms.INTERSOMATIC_DISTANCE]
                    <= distance,
                    distance
                    <= parameters[terms.MAX + terms.INTERSOMATIC_DISTANCE]
                )

        elif terms.MIN + terms.INTERSOMATIC_DISTANCE in parameters:

            def comparator(distance: float):
                return distance >= parameters[terms.MIN + terms.INTERSOMATIC_DISTANCE]

        elif terms.MAX + terms.INTERSOMATIC_DISTANCE in parameters:

            def comparator(distance: float):
                return distance <= parameters[terms.MAX + terms.INTERSOMATIC_DISTANCE]

        within_range = comparator(distances)
        return [pair for pair, is_in_range in zip(cell_id_pairs, within_range) if is_in_range]
