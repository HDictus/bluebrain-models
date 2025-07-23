"""Methods for models of brain circuits."""
from itertools import product
from typing import Iterable, List, Tuple

import bluepysnap as bp
import numpy as np
import pandas as pd
from analysis_neuro import terms

from bluebrain_models.parameter_utils import pre_post_params


PAIR_PARAMS = {
    term: term.description for term in
    [terms.MAX + terms.INTERSOMATIC_DISTANCE,
     terms.MIN + terms.INTERSOMATIC_DISTANCE,
     terms.MAX + terms.HORIZONTAL + terms.INTERSOMATIC_DISTANCE,
     terms.MIN + terms.HORIZONTAL + terms.INTERSOMATIC_DISTANCE,
     terms.MAX + terms.VERTICAL + terms.INTERSOMATIC_DISTANCE,
     terms.MIN + terms.VERTICAL + terms.INTERSOMATIC_DISTANCE,
     terms.MAX + terms.RESPONSE_CORRELATION,
     terms.MIN + terms.RESPONSE_CORRELATION,
     terms.MIN + terms.ORIENTATION_PREFERENCE_DIFFERENCE,
     terms.MAX + terms.ORIENTATION_PREFERENCE_DIFFERENCE]
}


class CellPairFilter:
    """Filters pairs of cells according to measurement parameters."""

    def __init__(self, circuit_model):
        """Initialize.

        Arguments:
            circuit_model: the BBPCircuitModel this belongs to.
        """
        # TODO: there are several operations at several sites involved in adding
        #   a min/max pair filter. Make it happen in one place only.
        self._filters = {
            terms.MAX + terms.INTERSOMATIC_DISTANCE: self._intersomatic_distance_filter,
            terms.MIN + terms.INTERSOMATIC_DISTANCE: self._intersomatic_distance_filter,
            terms.MAX + terms.HORIZONTAL + terms.INTERSOMATIC_DISTANCE: self._horizontal_intersomatic_distance_filter,
            terms.MIN + terms.HORIZONTAL + terms.INTERSOMATIC_DISTANCE: self._horizontal_intersomatic_distance_filter,
            terms.MAX + terms.VERTICAL + terms.INTERSOMATIC_DISTANCE: self._vertical_intersomatic_distance_filter,
            terms.MIN + terms.VERTICAL + terms.INTERSOMATIC_DISTANCE: self._vertical_intersomatic_distance_filter,
            terms.MAX + terms.RESPONSE_CORRELATION: self._rcorr_filter,
            terms.MIN + terms.RESPONSE_CORRELATION: self._rcorr_filter,
            terms.MIN + terms.ORIENTATION_PREFERENCE_DIFFERENCE: self._oripref_filter,
            terms.MAX + terms.ORIENTATION_PREFERENCE_DIFFERENCE: self._oripref_filter
        }
        self._circuit_model = circuit_model

    def __call__(self, parameters: dict):
        """Retrieve the pairs of cell ids corresponding to parameters."""
        if terms.COLUMN_RADIUS not in parameters:
            # TODO: should depend - e.g. cossell method, once implemented should not require this
            # TODO: implement cossell method
            parameters[terms.COLUMN_RADIUS] = 50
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

    def select_filters(self, parameters: dict):
        """Determine filter functions to run for given parameters."""
        return {
            filter for term, filter in self._filters.items() if term in parameters.keys()
        }

    def _horizontal_intersomatic_distance_filter(
        self,
        cell_id_pairs,
        parameters
    ):
        cell_id_pairs = list(cell_id_pairs)
        distances = self._circuit_model._get_horizontal_distance(cell_id_pairs)
        return self._distance_filter(
            parameters,
            cell_id_pairs,
            distances,
            min_=terms.MAX + terms.HORIZONTAL + terms.INTERSOMATIC_DISTANCE,
            max_=terms.MAX + terms.HORIZONTAL + terms.INTERSOMATIC_DISTANCE
        )

    def _vertical_intersomatic_distance_filter(
        self,
        cell_id_pairs,
        parameters
    ):
        cell_id_pairs = list(cell_id_pairs)
        distances = self._circuit_model._get_vertical_distance(cell_id_pairs)
        return self._distance_filter(
            parameters,
            cell_id_pairs,
            distances,
            min_=terms.MAX + terms.VERTICAL + terms.INTERSOMATIC_DISTANCE,
            max_=terms.MAX + terms.VERTICAL + terms.INTERSOMATIC_DISTANCE
        )
 
    def _intersomatic_distance_filter(
        self,
        cell_id_pairs: List[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]],
        parameters: pd.Series,
    ) -> Iterable[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]]:
        """Get cells with certain intersomatic distance."""
        cell_id_pairs = list(cell_id_pairs)

        # pylint: disable=protected-access
        distances = self._circuit_model._get_intersomatic_distance(cell_id_pairs)
        return self._distance_filter(
            parameters, 
            cell_id_pairs,
            distances,
            min_=terms.MIN + terms.INTERSOMATIC_DISTANCE,
            max_=terms.MAX + terms.INTERSOMATIC_DISTANCE
        )
    
    def _distance_filter(self, parameters, cell_id_pairs, distances, min_, max_):
        """Filter using distances distance."""
        if (
            min_ in parameters
            and max_ in parameters
        ):

            def comparator(distance: float):
                return np.logical_and(
                    parameters[terms.MIN + terms.INTERSOMATIC_DISTANCE]
                    <= distance,
                    distance
                    <= parameters[terms.MAX + terms.INTERSOMATIC_DISTANCE]
                )

        elif min_ in parameters:

            def comparator(distance: float):
                return distance >= parameters[terms.MIN + terms.INTERSOMATIC_DISTANCE]

        elif max_ in parameters:

            def comparator(distance: float):
                return distance <= parameters[terms.MAX + terms.INTERSOMATIC_DISTANCE]

        within_range = comparator(distances)
        return [pair for pair, is_in_range in zip(cell_id_pairs, within_range) if is_in_range]

    def _rcorr_filter(
        self,
        cell_id_pairs: List[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]],
        parameters: pd.Series
    ):
        cell_id_pairs = list(cell_id_pairs)
        cell_pairs_idx = pd.MultiIndex.from_tuples([(s[1], t[1]) for s, t in cell_id_pairs])
        rcorr = self._circuit_model._rcorr_for_pairs(cell_pairs_idx)
        

        if (
            terms.MIN + terms.RESPONSE_CORRELATION in parameters
            and terms.MAX + terms.RESPONSE_CORRELATION in parameters
        ):

            def comparator(distance: float):
                return np.logical_and(
                    parameters[terms.MIN + terms.RESPONSE_CORRELATION]
                    <= distance,
                    distance
                    <= parameters[terms.MAX + terms.RESPONSE_CORRELATION]
                )

        elif terms.MIN + terms.RESPONSE_CORRELATION in parameters:

            def comparator(distance: float):
                return distance >= parameters[terms.MIN + terms.RESPONSE_CORRELATION]

        elif terms.MAX + terms.RESPONSE_CORRELATION in parameters:

            def comparator(distance: float):
                return distance <= parameters[terms.MAX + terms.RESPONSE_CORRELATION]

        within_range = comparator(rcorr)
        return [pair for pair, is_in_range in zip(cell_id_pairs, within_range) if is_in_range]


    def _oripref_filter(
        self,
        cell_id_pairs: List[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]],
        parameters: pd.Series
    ):
        cell_id_pairs = list(cell_id_pairs)
        pre_prefs = self._circuit_model._pref_orientation_for_cells(
            [pre[1] for pre, post in cell_id_pairs])
        post_prefs = self._circuit_model._pref_orientation_for_cells(
            [post[1] for pre, post in cell_id_pairs])
        diff = _angle_diffs(pre_prefs.values, post_prefs.values)

        if (
            terms.MIN + terms.ORIENTATION_PREFERENCE_DIFFERENCE in parameters
            and terms.MAX + terms.ORIENTATION_PREFERENCE_DIFFERENCE in parameters
        ):

            def comparator(distance: float):
                return np.logical_and(
                    parameters[terms.MIN + terms.ORIENTATION_PREFERENCE_DIFFERENCE]
                    <= distance,
                    distance
                    <= parameters[terms.MAX + terms.ORIENTATION_PREFERENCE_DIFFERENCE]
                )

        elif terms.MIN + terms.ORIENTATION_PREFERENCE_DIFFERENCE in parameters:

            def comparator(distance: float):
                return distance >= parameters[terms.MIN + terms.ORIENTATION_PREFERENCE_DIFFERENCE]

        elif terms.MAX + terms.ORIENTATION_PREFERENCE_DIFFERENCE in parameters:

            def comparator(distance: float):
                return distance <= parameters[terms.MAX + terms.ORIENTATION_PREFERENCE_DIFFERENCE]

        within_range = comparator(diff)
        return [pair for pair, is_in_range in zip(cell_id_pairs, within_range) if is_in_range]


# TODO: actually need to test this too
def _angle_diffs(angles1, angles2):
    diff = np.abs(np.abs(np.abs(180.0 - np.abs(angles1 - angles2) % 360.0) - 90.0) - 90.0)
    return diff
    
    
