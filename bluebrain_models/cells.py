"""Tools for filtering cells according to parameters.

The properties of cells measured in experiments do not always map neatly onto the properties
stored for the cells in a circuit or simulation.
This module contains a class which maps given properties using the standardized terminology
in analysis_neuro.terminology to cells in the circuit which represent the corresponding population.
"""
import logging
from itertools import chain
import warnings
from lazy import lazy
import numpy as np
import pandas as pd

from bluepysnap import exceptions
from bluepysnap.bbp import Cell
from analysis_neuro import terminology as terms
from analysis_neuro.mtypes import resolve
from bluebrain_models.snap_utils import concat_populations
from bluebrain_models.parameter_utils import\
    ParameterWarning, update_intersect_existing


logger = logging.getLogger(__name__)


CELL_PARAMETERS = {
    term: term.description
    for term in [
        terms.LAYER,
        terms.REGION,
        terms.MTYPE,
        terms.COLUMN_RADIUS,
        terms.SPIKING_CLASS,
        terms.SYNAPSE_CLASS,
        terms.GENE_EXPRESSION,
    ]
}


# pylint: disable=too-few-public-methods
class CellFilter:
    """Class for identifying cells which match a set of parameters."""

    def __init__(self, circuit_model, node_set=None):
        """Initialize.

        Arguments:
            circuit_model: the circuit model this belongs to.
        """
        self._cell_groups = {}
        self._columns = {}
        self._circuit_model = circuit_model
        self._filters = {
            terms.LAYER: self._layer_filter,
            terms.REGION: self._region_filter,
            terms.MTYPE: self._mtype_filter,
            terms.COLUMN_RADIUS: self._column_radius_filter,
            terms.SPIKING_CLASS: self._spiking_class_filter,
            terms.GENE_EXPRESSION: self._gene_expression_filter,
            terms.SYNAPSE_CLASS: self._synapse_class_filter,
        }
        self._node_set = node_set
        for k in self._filters:
            assert (
                k in CELL_PARAMETERS
            ), f"parameter {k} is undocumented: add it to SUPPORTED_PARAMS"

    @property
    def _circuit(self):
        # pylint: disable=protected-access
        return self._circuit_model._circuit

    @property
    def _atlas(self):
        return self._circuit_model.atlas

    def __call__(self, parameters: dict, use_cache=True):
        """Retrieve the cell ids corresponding to parameters."""
        identifier = tuple((k, v) for k, v in parameters.items() if k in CELL_PARAMETERS)
        if use_cache and identifier in self._cell_groups:
            return self._cell_groups[identifier]
        cell_group = {}
        for param in parameters.keys():
            if param not in self._circuit_model.SUPPORTED_PARAMS:
                warnings.warn(
                    ParameterWarning(
                        f"unknown parameter {param}. ignoring.\n"
                        "Assumption: all cells in the model satisfy"
                        f" the requirement {param}: {parameters[param]}"
                    )
                )
                continue
            if param in self._filters and not pd.isna(parameters[param]):
                translated = self._filters[param](parameters)
                cell_group = update_intersect_existing(cell_group, translated)

        if self._node_set:
            nodeset = pd.DataFrame(self._circuit.nodes.ids(self._node_set),
                                   columns=['population', 'node_id'])
            cell_group = update_intersect_existing(
                cell_group,
                {'population': list(nodeset.population.unique()),
                 'node_id': list(nodeset['node_id'])})

        if 'node_id' in cell_group:
            if 'population' not in cell_group:
                raise NotImplementedError(
                    "Parameter translators must specify a population alongside node id. "
                    "Otherwise, cells with that id will be taken from all populations")
            populations = cell_group['population']
            if isinstance(populations, list) and len(populations) > 1:
                raise NotImplementedError(
                    "Pairing multiple populations with node_id in a cell group query "
                    "is currently unsupported. "
                    "If using multiple populations was intentional, "
                    " please make a pull request to add support for it.")

        ids = set(self._circuit.nodes.ids(cell_group))
        self._cell_groups[identifier] = ids
        if len(ids) == 0:
            warnings.warn(f"empty cell group: {identifier}", Warning)
        return ids

    def _spiking_class_filter(self, params: dict):
        """Get cells of the given spiking class.

        Assumes all FS cells have a NAC etype and all other etypes are RS.
        """
        all_etypes = concat_populations(
            self._circuit.nodes.get, properties=["etype"])['etype'].unique()
        etypes_by_spiking_class = {
            "FS": [et for et in all_etypes if "NAC" in et],
            "RS": [et for et in all_etypes if "NAC" not in et],
        }
        spiking_class = params[terms.SPIKING_CLASS]
        return {"etype": etypes_by_spiking_class[spiking_class]}

    def _synapse_class_filter(self, params: dict):
        return {"synapse_class": params[terms.SYNAPSE_CLASS]}

    def _column_radius_filter(self, param: dict):
        """Filter cells in a column of a given radius, centered on a region.

        requires both REGION and COLUMN_RADIUS from analysis_neuro.terminology
        to be in param.
        """
        if terms.REGION not in param:
            column_id = param[terms.COLUMN_RADIUS]
            neurons = self._circuit.nodes.ids()
        else:
            column_id = (param[terms.REGION], param[terms.COLUMN_RADIUS])
            if column_id in self._columns:
                return self._columns[column_id]
            neurons = self._region_filter(param)
        positions = concat_populations(
            self._circuit.nodes.get,
            neurons, properties=["x", "y", "z"])
        if 'center_x' in param:
            center = pd.Series(
                [param['center_x'],
                 param['center_y'],
                 param['center_z']],
                index=['x', 'y', 'z']
            )
        else:
            center = positions.mean(axis=0)
        # pylint: disable=protected-access
        if self._atlas is None:
            direction_vector = np.array([0, 1, 0])
        else:
            direction_vector = self._atlas._direction_vectors().lookup(center.values)

        displacements = positions - center

        parallel_component = (
            np.dot(displacements, direction_vector)[:, np.newaxis] * direction_vector[np.newaxis, :]
        )
        perpendicular_component_size = np.linalg.norm(displacements - parallel_component, axis=-1)
        in_column = perpendicular_component_size < param[terms.COLUMN_RADIUS]
        ids = positions[in_column].index
        # we are going to assume each column will cover only one node set
        populations = ids.get_level_values(0).unique()
        if len(populations) > 1:
            raise NotImplementedError(
                "column spans multiple node populations. We don't know how to handle this."
                "Please make a pull request to handle this")
        query = {'node_id': list(ids.get_level_values(1)),
                 'population': populations[0]}
        self._columns[column_id] = query
        return query

    @lazy
    def _int_layers(self):
        return isinstance(
            concat_populations(
                self._circuit.nodes.get, properties=['layer'])['layer'].iloc[0],
            (int, np.integer))

    def _layer_filter(self, params: dict):
        """Return cells corresponding to the layer parameter in params."""
        if params[terms.LAYER] == "L23":
            if not self._int_layers:
                layer = ['2', '3']
            else:
                layer = [2, 3]
        else:
            layer = params[terms.LAYER][1]
            # the sscx suddenly has string layers for some reason
            if self._int_layers:
                layer = int(layer)
        return {"layer": layer}

    def _region_filter(self, params: dict):
        """Return cells corresponding to the region parameter in params."""
        # pylint: disable=protected-access
        if self._atlas is None:
            # an O1 circuit doesn't have a 'region'
            return {}
        region = params[terms.REGION]
        if self._circuit_model._stand_in_regions is not None:
            region = self._circuit_model._stand_in_regions.get(region, region)
        subregions = self._atlas._subregion_acronyms(region)

        if self._circuit_model._appended_hemisphere:
            subregions = [subregion + "@left" for subregion in subregions] + [
                subregion + "@right" for subregion in subregions
            ]

        return {Cell.REGION: subregions + [region]}

    def _mtype_filter(self, params: dict):
        """Return cells corresponding to the mtype parameter in params."""
        return {Cell.MTYPE: list(resolve(params[terms.MTYPE]))}

    @property
    def mclasses(self):
        try:
            return concat_populations(
                self._circuit.nodes.get,
                properties=['mclass'])['mclass'].unique()
        except exceptions.BluePySnapError:
            return None
    
    def _gene_expression_filter(self, params: dict):
        """!!! THIS IS NOT A FULL IMPLEMENTATION !!!

        Get cells of the given gene expression.

        Assumes all PV expressing cells are either basket (LBC, SBC, NBC) or chandelier (ChC) cells.
        Assumes all Sst expressing cells are martinotti cells (MC) or double-bouquet cells (DBCs).
        """

        mclasses = self.mclasses
        # TODO: add unit test
        if mclasses is not None:
            ge = params[terms.GENE_EXPRESSION]
            if ge == 'PV':
                ge = 'Pvalb'
            return {'mclass': [mc for mc in mclasses if ge in mc]}
        logger.info("Using incomplete implementation of the gene expression filter.")
        gene_mtype = {
            "PV": ["LBC", "SBC", "NBC", "CHC"],
            "Sst": ["MC", "DBC"],
            "Vip": ["BP", "BTC"]
        }

        try:
            query = {
                Cell.MTYPE: list(
                    chain.from_iterable(
                        resolve(mtype) for mtype in gene_mtype[params[terms.GENE_EXPRESSION]]
                    )
                )
            }
        except KeyError as error:
            raise ValueError("Gene expression filter is not fully implemented.") from error

        return query

    @lazy
    def _is_paxinos_watson(self):
        return "S1HL" in (
            concat_populations(
                self._circuit.nodes.get,
                properties=[Cell.REGION]
            )[Cell.REGION].unique())
