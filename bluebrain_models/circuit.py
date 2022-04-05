from dataclasses import dataclass
from lazy import lazy
from os import PathLike
from pathlib import Path
from analysis_library import terminology as terms
import bluepy as bp
import numpy as np
import pandas as pd
from types import MethodType


def _listify_params(paramthings):
    from .atlas import _listify
    return {key: _listify(value) for key, value in paramthings.items()}

# TODO: models should warn when argument is not used
# TODO: circuit_wrapper should be part of this library. maybe?
# TODO: make model modular
# TODO: model should include metadata, which can be specified or loaded from nexus
#   includes name, species, age... (what else?)


# TODO: add the tests for these cases
def select_region_filter(properties):

    def ignore_region(cells_frame, params):
        import warnings
        warnings.warn("region is not defined for O1 circuit")
        return cells_frame

    def conventional_region(cells, params):
        """The circuit uses Blue Brain Atlas regions"""
        return cells[np.isin(cells[bp.Cell.REGION],
                             params[terms.REGION])]

    def separate_hemispheres(cells, params):
        """the circuit uses Blue Brain Atlas regions with hemisphere appended"""
        cell_regions = []
        for region in params[terms.REGION]:
            cell_regions += [f"{region}@left", f"{region}@right"]
        # TODO: this will be repeated in most cases. should we really not just use the translator?
        # TODO: YES because not everything will be in the dataframe!
        # depth for example, is not
        return cells[np.isin(cells[bp.Cell.REGION], cell_regions)]

    if properties.O1:
        return ignore_region
    if properties.hemispheres_in_region:
        return separate_hemispheres
    return conventional_region


# TODO: add the tests for these cases
def select_layer_filter(circuit_properties):
    """
    returns a method for translating layers of circuit
    with CircuitProperties circuit_properties.
    """

    def string_layers(cells, params):
        return cells[
            np.isin(cells[circuit_properties.layer_property], [
                v if v != "RT" else "Rt"
                for v in params[terms.LAYER]])
        ]

    def int_layers(cells, params):
        """
        layers in circuit are integers.
        sets 'layer' in cell_properties to integer representation of value
        """
        return cells[
            np.isin(
                cells[circuit_properties.layer_property],
                [int(v[1]) for v in params[terms.LAYER]])]

    if (circuit_properties.layer_type == int):
        return int_layers

    return string_layers

# pylint: disable=W0613
def select_mtype_translator(circuit_properties):
    """
    selects a method for translating mtypes for circuit with
    CircuitProperties circuit_properties

    presently this will always be a method converting
    terms.MTYPE to bp.Cell.MTYPe
    """
    def filter_mtype(cells, params):
        """assumes mtypes are simply as passed"""
        return cells[np.isin(cells[bp.Cell.MTYPE], params[terms.MTYPE])]
    return filter_mtype


FILTER_SELECTORS = {
    terms.REGION: select_region_filter,
    terms.LAYER: select_layer_filter,
    terms.MTYPE: select_mtype_translator
}


def _bind(function, obj):
    if function:
        return MethodType(function, obj)
    return function


@dataclass
class CircuitModel:

    circuit_path: PathLike
    label: str = 'in-silico'
    cache: PathLike = None
    cell_filters: dict = None

    atlas_params: dict = None

    """Solely for demo purposes"""
    _O1_test_fail: bool = False

    def __post_init__(self):
        self.circuit_path = Path(self.circuit_path)
        if not str(self.circuit_path).endswith("Config"):
            self.circuit_path = Path(self.circuit_path) / "CircuitConfig"
        if self._O1_test_fail:
            self._properties.O1 = False
        if self.cache is not None:
            self.cache = Path(self.cache)

        if self.cell_filters is None:
            self.cell_filters = {}

        self._cell_filters = {
            parameter: (_bind(self.cell_filters.get(parameter, False), self)
                        or FILTER_SELECTORS[parameter](self._properties))
            for parameter in list(self.cell_filters) + list(FILTER_SELECTORS)}


    @lazy
    def _circuit(self):
        return bp.Circuit(str(self.circuit_path))

    @lazy
    def atlas_model(self):
        from .atlas import AtlasModel
        if self.atlas_params:
            parameters = self.atlas_params
        else:
            parameters = {}
        try:
            return AtlasModel(self._circuit.atlas.dirpath, **parameters)
        except KeyError:
            raise TypeError("no atlas for this circuit, spatial calculations unavailable")

    @lazy
    def _properties(self):
        return CircuitProperties(self._circuit)

    def _get_cells(self, params):
        # TODO: really this should be up to some caching object to determine
        #   should just be incorporated into the cell filtering
        cells = self._circuit.cells.get()
        for parameter in params:
            if parameter in self._cell_filters:
                cells = self._cell_filters[parameter](cells, _listify_params(params))
            else:
                from warnings import warn
                warn(Warning(f"unknown cell parameter: {parameter}, ignoring"))

        return cells

    def _check_cache(self, region):
        path = (self.cache / f"{region}.csv")
        if path.exists():
            return pd.read_csv(path)
        cells = self._filter_cells(self._circuit._circuit.cells.get(),
                                   {terms.REGION: region})
        cells.to_csv(path)
        return cells

    def num_cells(self, params):
        cells = self._get_cells(params)
        return len(cells.index)

    def region_volume(self, params):
        return self.atlas_model.region_volume(params)

    def cell_density(self, params):
        return self.num_cells(params) / self.region_volume(params)


class CircuitProperties():
    """
    determine the translation-relevant properties of a circuit

    these properties are defined as lazy attributes, and determined
    only as they are needed
    """

    def __init__(self, circuit):
        self._circuit = circuit

    # pylint: disable=C0103
    @lazy
    def O1(self):
        """
        whether or not the circuit is O1-style.
        if the circuit has no atlas, it is assumed to be O1
        if the circuit atlas has an O1 region, it is assumed to be O1
        """
        # pylint: disable=C0103
        def is_O1_atlas(atl):
            rmap = atl.load_region_map()
            return len(rmap.find("O1", "acronym")) > 0

        try:
            return is_O1_atlas(self._circuit.atlas)
        except KeyError:
            return True

    @lazy
    def _test_cell(self):
        return self._circuit.cells.get(1)

    @lazy
    def hemispheres_in_region(self):
        """
        whether or not the circuit's regions include a hemisphere
        suffix
        """
        if bp.Cell.REGION not in self._test_cell.keys():
            return False
        return '@left' in self._test_cell[bp.Cell.REGION]\
            or '@right' in self._test_cell[bp.Cell.REGION]

    @lazy
    def layer_property(self):
        """
        the bluepy property used to note the layer of a cell
        if bp.Cell.LAYER is present, it is assumed that it is used for this
        otherwise it is assumed to be bp.Cell.REGION
        """
        if bp.Cell.LAYER in self._test_cell.keys():
            return bp.Cell.LAYER
        if bp.Cell.REGION in self._test_cell.keys():
            return bp.Cell.REGION
        return None

    @lazy
    def layer_type(self):
        """
        the type used to describe the layer
        Usually a string, but may be an int.
        uses layer_property to check the circuit for the layer's type
        """
        if self.layer_property is None:
            return None
        ltype = type(self._test_cell[self.layer_property])
        if issubclass(ltype, np.integer):
            ltype = int
        return ltype

    @lazy
    def mtypes(self):
        """names of all the mtypes that exist in the circuit"""
        return self._circuit.cells.mtypes

    @lazy
    def column_property(self):
        """
        the bluepy.Cell attrib which contains cells column data
        (or None if no such data in the cellcollection
        """
        if bp.Cell.MINICOLUMN in self._test_cell:
            return bp.Cell.MINICOLUMN
        if bp.Cell.HYPERCOLUMN in self._test_cell:
            return bp.Cell.HYPERCOLUMN
        if (
                bp.Cell.REGION in self._test_cell
                and '_Column' in self._test_cell[bp.Cell.REGION]):
            return bp.Cell.REGION
        return None

    @lazy
    def circuit_region_class(self):
        """
        the type of the circuit (Cortex, Hippocampus, or Thalamus)
        necessary to load the correct neurodamus module
        """
        if self.layer_property is None:
            return 'Unknown'
        cortexlayers = {1, 2, 3, 4, 5, 6, 'L1', 'L2', 'L3', 'L4', 'L5', 'L6'}
        if self._test_cell[self.layer_property] in cortexlayers:
            return 'Cortex'
        return 'Unknown'
