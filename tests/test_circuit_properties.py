from mock import Mock
import pytest as pyt
import pandas as pd
import numpy as np
import bluepy as bp
import voxcell
from bluebrain_models.circuit import CircuitProperties


class MockAtlas():

    def __init__(self, files_in_atlas, hierarchy_dict):
        self._hierarchy_dict = hierarchy_dict

    def load_region_map(self):
        return voxcell.RegionMap.from_dict(self._hierarchy_dict)


PROPERTIES = (
    'O1', 'layer_property', 'layer_type', 'hemispheres_in_region',
    'mtypes', 'column_property')



def test_recognizes_O1_by_atlas():
    mockcircuit = Mock()
    mockcircuit.atlas = MockAtlas({}, {'name': 'O1',
                                       'acronym': 'O1',
                                       'id': 1})
    props = CircuitProperties(mockcircuit)
    assert props.O1
    non_O1_mockcircuit = Mock()
    non_O1_mockcircuit.atlas = MockAtlas({}, {'name': 'No',
                                              'acronym': 'No',
                                              'id': 1})
    non_O1_props = CircuitProperties(non_O1_mockcircuit)
    assert not non_O1_props.O1

def test_circuit_no_atlas_is_O1():
    class ErrorAtlasMock:
        """raises keyerror like bluepy circuit without atlas"""
        @property
        def atlas(self):
            raise KeyError()
        pass
    assert CircuitProperties(ErrorAtlasMock()).O1

def test_recognizes_layer_as_layer_by_cells():
    mockcircuit = Mock()
    def mocked_cells_get(*args, **kwargs):
        if isinstance(args[0], int):
            return pd.Series({bp.Cell.LAYER: 1})
    mockcircuit.cells.get = mocked_cells_get
    props = CircuitProperties(mockcircuit)
    assert props.layer_property == bp.Cell.LAYER

def test_recognizes_numpy_ints_as_int():
    mockcircuit = Mock()
    def mocked_cells_get(*args, **kwargs):
        if isinstance(args[0], int):
            return pd.Series({bp.Cell.LAYER: np.int64(1)})
    mockcircuit.cells.get = mocked_cells_get
    props = CircuitProperties(mockcircuit)
    assert props.layer_type == int

def test_recognizes_hemisphere_in_region_by_left_or_right():
    mockcircuit = Mock()
    def mocked_cells_get(*args, **kwargs):
        if isinstance(args[0], int):
            return pd.Series({bp.Cell.REGION: 'SSp-ll@left'})
    mockcircuit.cells.get = mocked_cells_get
    props = CircuitProperties(mockcircuit)
    assert props.hemispheres_in_region == True

def test_no_hemi_in_region():
    mockcircuit = Mock()
    def mocked_cells_get(*args, **kwargs):
        if isinstance(args[0], int):
            return pd.Series({bp.Cell.REGION: 'SSp-ll'})
    mockcircuit.cells.get = mocked_cells_get
    props = CircuitProperties(mockcircuit)
    assert props.hemispheres_in_region == False

def test_circuit_mtypes():
    mockcircuit = Mock()
    mockcircuit.cells.mtypes = [
        'AN_MTYPE', 'ANOTHER_MTYPE', 'THIRD_MTYPE']
    props = CircuitProperties(mockcircuit)
    assert props.mtypes == mockcircuit.cells.mtypes

def test_recognizes_column_property():
    mockcircuit = Mock()
    def mocked_cells_get(prop):
        def mocked(*args, **kwargs):
            return pd.Series({prop: 'mc2_Column'})
        return mocked
    mockcircuit.cells.get = mocked_cells_get(bp.Cell.HYPERCOLUMN)
    props = CircuitProperties(mockcircuit)
    assert props.column_property == bp.Cell.HYPERCOLUMN
    mockcircuit.cells.get = mocked_cells_get(bp.Cell.MINICOLUMN)
    props = CircuitProperties(mockcircuit)
    assert props.column_property == bp.Cell.MINICOLUMN

def test_properties_does_not_assume_any_column():
    """
    some circuits may be missing properties in their cellcollection
    for example, bp.Cell.REGION may be missing. This should not cause
    any property to crash
    """
    def mocked_cells_get(prop):
        return pd.Series({})
    mockcircuit = Mock()
    mockcircuit.cells.get = mocked_cells_get
    # to fool the atlas-side properties
    def raise_err(*args, **kwargs):
        raise KeyError
    mockcircuit.atlas.load_region_map = raise_err
    properties = CircuitProperties(mockcircuit)
    for prop in PROPERTIES:
        getattr(properties, prop)

def test_recognizes_cortex_by_layer_labels():
    """
    presently the only circuits with numbered layers are cortical ones
    this is currently the most reliable way to identify them
    """
    mock_layer_prop = 'Layer'
    mockcircuit = Mock()
    mockcircuit.cells.get = Mock(return_value=pd.Series({mock_layer_prop: 1}))
    properties = CircuitProperties(mockcircuit)
    properties.layer_property = mock_layer_prop
    assert properties.circuit_region_class == 'Cortex'

    mockcircuit_str = Mock()
    mockcircuit.cells.get = Mock(return_value=pd.Series({mock_layer_prop: 'L2'}))
    assert properties.circuit_region_class == 'Cortex'

@pyt.mark.xfail
def test_recognizes_hippocampus():
    assert False, "TODO: implement"

@pyt.mark.xfail
def test_recognizes_thalamus():
    assert False, "TODO: implement"
