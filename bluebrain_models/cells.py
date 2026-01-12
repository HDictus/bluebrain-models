"""Tools for filtering cells according to parameters.

The properties of cells measured in experiments do not always map neatly onto the properties
stored for the cells in a circuit or simulation.
This module contains a class which maps given properties using the standardized terminology
in analysis_neuro.terminology to cells in the circuit which represent the corresponding population.
"""
import logging
from itertools import chain
import warnings
import copy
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
        terms.SMIZELL_TYPE,
    ]
}


# pylint: disable=too-few-public-methods
class CellFilter:
    """Class for identifying cells which match a set of parameters."""

    # it is assumed that if a cylinder of this radius is taken
    # its contents will be free from edge effects
    RADIUS_NO_EDGE_EFFECTS = 500
    # target surface area to cover when sampling columns
    # used to determine how many columns of a given radius
    # are needed to give a representative sample of the model
    _columns_sample_area = np.pi * RADIUS_NO_EDGE_EFFECTS**2

    # TODO: we only need to sample properties 
    def __init__(self, circuit_model, circuit):
        """Initialize.

        Arguments:
            circuit_model: the circuit model this belongs to.
        """
        self.CELL_PARAMETERS = CELL_PARAMETERS.copy()
        self._cell_groups = {}
        self._columns = {}
        self._circuit = circuit
        self._circuit_model = circuit_model
        self._filters = {}
        self.add_filters({
            terms.LAYER: self._layer_filter,
            terms.REGION: self._region_filter,
            terms.MTYPE: self._mtype_filter,
            terms.COLUMN_RADIUS: self._column_radius_filter,
            terms.SPIKING_CLASS: self._spiking_class_filter,
            terms.GENE_EXPRESSION: self._gene_expression_filter,
            terms.SYNAPSE_CLASS: self._synapse_class_filter,
            terms.SMIZELL_TYPE: self._smizell_type_filter
        })
        #self._node_set = node_set
        for k in self._filters:
            assert (
                k in CELL_PARAMETERS
            ), f"parameter {k} is undocumented: add it to SUPPORTED_PARAMS"
        self._rng = np.random.default_rng(1)

    def add_filters(self, filters):
        # TODO: test overriding extant filter
        self._filters.update(**filters)
        for key in filters:
            self.CELL_PARAMETERS[key] = key.description if hasattr(key, 'description') else 'no documentation'

    @property
    def _atlas(self):
        return self._circuit_model.atlas

    def __call__(self, parameters: dict, use_cache=True):
        """Retrieve the cell ids corresponding to parameters."""
        identifier = tuple((k, v) for k, v in parameters.items() if k in self.CELL_PARAMETERS)
        if use_cache and identifier in self._cell_groups:
            return self._cell_groups[identifier]
        cell_group = {}
        for param in parameters.keys():
            #import pdb; pdb.set_trace()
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
            column_id = (param[terms.COLUMN_RADIUS], )
        else:
            column_id = (param[terms.REGION], param[terms.COLUMN_RADIUS])
            
        #import pdb; pdb.set_trace()
        if 'column_num' in param:
            column_id += (param['column_num'], )

        if column_id in self._columns:
            return self._columns[column_id]
        displacement_from_center = self._displacement_from_center(param)
        if displacement_from_center is None:
            # no spatial information for this region (e.g. projection)
            # ignore column parameter
            return {}
        perpendicular_component_size = np.linalg.norm(displacement_from_center, axis=-1)
        in_column = perpendicular_component_size < param[terms.COLUMN_RADIUS]
        ids = displacement_from_center[in_column].index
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

    # TODO: unit test for non-default center
    def _displacement_from_center(self, param):
        if terms.REGION not in param:
            neurons = self._circuit.nodes.ids()
        else:
            neurons = self._region_filter(param)

        positions = concat_populations(
            self._circuit.nodes.get,
            neurons, properties=["x", "y", "z"])
        if len(positions.columns) == 0:
            return None
        if 'center_x' in param:
            center = pd.Series(
                [param['center_x'],
                 param['center_y'],
                 param['center_z']],
                index=['x', 'y', 'z']
            )
        elif 'column_num' in param:
            center = self._choose_random_center(param)
        else:
            center = positions.mean(axis=0)
        return self._position_to_displacement(positions, center)
    
    def _choose_random_center(self, param):
        center_query = {terms.COLUMN_RADIUS: self.RADIUS_NO_EDGE_EFFECTS}
        if terms.REGION in param:
            center_query[terms.REGION] = param[terms.REGION]
        central_nodes = self._column_radius_filter(center_query)
        central_positions = concat_populations(
            self._circuit.nodes.get,
            central_nodes, properties=["x", "y", "z"])
        centernode = self._rng.integers(len(central_positions))
        center = central_positions.iloc[centernode]
        return center

    def _position_to_displacement(self, positions, center):

        # pylint: disable=protected-access
        if self._atlas is None:
            direction_vector = np.array([0, 1, 0])
        else:
            direction_vector = self._atlas._direction_vectors().lookup(center.values)

        displacements = positions - center

        parallel_component = (
            np.dot(displacements, direction_vector)[:, np.newaxis] * direction_vector[np.newaxis, :]
        )
        return pd.DataFrame(
            displacements - parallel_component, 
            columns=['x', 'y', 'z'], 
            index=positions.index)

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
        if self._atlas is None and _no_region(self._circuit.nodes):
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
        """Get cells expressing a particular gene based on their mclass."""

        mclasses = self.mclasses
        # TODO: we should find a way to automatically enforce gene names
        if mclasses is not None:
            ge = params[terms.GENE_EXPRESSION]
            if ge == 'PV':
                ge = 'Pvalb'
            if ge not in ['Sst', 'Pvalb', 'Vip', 'Lamp5']:
                return {}
            return {'mclass': [mc for mc in mclasses if ge in mc]}
        raise NotImplementedError("Cannot query gene expression without mclass")

    @lazy
    def _is_paxinos_watson(self):
        return "S1HL" in (
            concat_populations(
                self._circuit.nodes.get,
                properties=[Cell.REGION]
            )[Cell.REGION].unique())

    def _smizell_type_filter(self, params: dict):
        smizell_type = params[terms.SMIZELL_TYPE]
        inh_mclasses = {
            'DTC': 'Sst',
            'PTC': 'Pvalb', 
            'ITC': 'Vip',
            'STC': 'Lamp5'
        }

        try:
            mclass = inh_mclasses[smizell_type]
            mclasses = concat_populations(
                self._circuit.nodes.get, properties=['mclass']
            )['mclass'].unique()
            return {'mclass': [mc for mc in mclasses if mclass in mc]}
        except KeyError:
            exc_mtypes = {
                "L2a": ["L2_TPC:B"], 
                "L2b": ["L2_TPC:A"], 
                "L2c": ["L2_TPC:A"],
                "L3a": ["L3_TPC:A"], 
                "L3b": ["L3_TPC:A"], 
                "L3c": ["L3_TPC:C"], 
                "L4a": ["L4_TPC"], 
                "L4b": ["L4_UPC"], 
                "L4c": ["L4_UPC"], 
                "L5a": ["L5_TPC:C"], 
                "L5b": ["L5_TPC:C"], 
                "L5ET": ["L5_TPC:A"], 
                "L5NP": ["L5_TPC:B"], 
                'L6tall-a': ['L6_TPC:A'],
                'L6tall-b': ['L6_TPC:A'],
                'L6tall-c': ['L6_TPC:A'],
                'L6short-a': ['L6_UPC'],
                'L6short-b': ['L6_TPC:C', 'L6_IPC', 'L6_BPC'],
                'L6wm': ['None']
            }
            return {'mtype': exc_mtypes[smizell_type]}

def _no_region(nodesobj):
    for name, nodes in nodesobj.items():
        if 'region' in nodes.property_names:
            return False
    return True