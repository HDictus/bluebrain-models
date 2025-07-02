from bluebrain_models import cells
import analysis_neuro as an
from analysis_neuro import terms
import numpy as np
import pandas as pd
import pytest as pyt
import mock


def setup():
    # TODO: I think we need to make a test bluepysnap circuit. Or a more general interface?
    nodes = pd.DataFrame({
        'population': ['one'] * 10 + ['two'] * 10,
        'node_id': list(range(10)) + list(range(10)),
        'p': list(range(5)) * 4,
        'o': [0, 1, 2, 3] * 5
    }).set_index(['population', 'node_id'])
    
    def get(group={}, properties=None):
        grp = nodes.etl.q(group)
        if properties is not None:
            grp = grp[properties]
        return list(grp.groupby(grp.index.get_level_values(0)))
    
    mock_circuit = mock.Mock(nodes=mock.Mock(
        get=get,
        ids=lambda x: print(x) or _tuplify(nodes.etl.q(x))))

    filt = cells.CellFilter(
        mock.Mock(
            SUPPORTED_PARAMS={
                'new parameter': '', 
                'other parameter': '', 
                'intersecting parameter': '',
                'intersecting nonlist': '', 
                **cells.CELL_PARAMETERS}, 
            _appended_hemisphere=False,
            _stand_in_regions={},
            _atlas=mock.Mock(_stand_in_regions=None)), # TODO: make unnecessary
        mock_circuit
    )

    filt.add_filters(
        {'new parameter': lambda p: {'p': [1, 2, p['new parameter']]},  
         'other parameter': lambda o: {'o': [3, 4, o['other parameter']]},
         'intersecting parameter': lambda i: {'p': [i['intersecting parameter']]},
         'intersecting nonlist': lambda i: {'p': i['intersecting nonlist']}}   
    )
    return filt, nodes


def _tuplify(df):
    return [tuple(i) for i in df.index]


def test_query_uses_filter_for_parameter():
    filt, nodes = setup()
    print(nodes.etl.q({'p': [1, 2, 6]}), nodes.loc[list(filt({'new parameter': 6}))])
    assert filt({'new parameter': 6}) == set(_tuplify(nodes.etl.q({'p': [1, 2, 6]})))


def test_empty_query():
    filt, nodes = setup()
    assert filt({}) == set(_tuplify(nodes))


def test_query_combines():
    filt, nodes = setup()
    assert filt({'new parameter': 3, 'other parameter': 1}) ==\
        set(_tuplify(nodes.etl.q({'p': [1, 2, 3], 'o': [3, 4, 1]})))


def test_query_intersects():
    filt, nodes = setup()
    assert filt({'new parameter': 5, 'intersecting parameter': 2}) ==\
        set(_tuplify(nodes.etl.q({'p': [2]})))
    assert filt({'new parameter': 5, 'intersecting nonlist': 2}) ==\
        set(_tuplify(nodes.etl.q({'p': [2]})))
       
 
def test_layer_filter_to_int_layer():
    filt, nodes = setup()
    nodes['layer'] = 1
    res = filt._layer_filter({terms.LAYER: 'L4'}) 
    assert res == {'layer': [4]} or res ==  {'layer': 4}


def test_layer_filter_to_str_int():
    filt, nodes = setup()
    nodes['layer'] = '1'
    res = filt._layer_filter({terms.LAYER: 'L4'}) 
    assert res == {'layer': ['4']} or res ==  {'layer': '4'}


def test_layer_23():
    filt, nodes = setup()
    nodes['layer'] = '2'
    res = filt._layer_filter({terms.LAYER: 'L23'}) 
    assert res == {'layer': ['2', '3']} or res ==  {'layer': ['2', '3']}
    

def test_warns_on_unknown_parameter():
    """
    When an unknown parameter is provided to a cell-based query for the
    model, it should warn that it is ignoring it, and then proceed.

    The warning should clarify what the decision to ignore represents
    scientifically:
        namely that all the cells in the model satisfy the parameter
    """
    filt, nodes = setup()
    matchstr = (
        r"unknown parameter.*\nAssumption: all cells in the model"
        r" satisfy the requirement unknown: 0"
    )
    with pyt.warns(match=matchstr) as w:
        filt({'unknown': 0})
        

def test_region_stand_in():
    filt, nodes = setup()
    filt._atlas._subregion_acronyms = lambda x: [] # TODO: make mock unnecessary
    nodes['region'] = ['S1HL'] * 10 + ['LGd'] * 10
    filt._circuit_model._stand_in_regions = {'VISp': 'S1HL'} # TODO: make mock unnecessary
    assert filt._filters[terms.REGION]({terms.REGION: 'VISp'}) == {'region': ['S1HL']}


def test_region_uses_subregions():
    filt, nodes = setup()
    filt._circuit_model._stand_in_regions = {}
    filt._atlas._subregion_acronyms = lambda x: {'LGd': ['LGd-co', 'LGd-sh']}[x] # TODO: make mock unnecessary
    nodes['region'] = ['LGd'] * 10 + ['LGd-sh'] * 5 + ['LGd-co'] * 5
    result = filt._filters[terms.REGION]({terms.REGION: 'LGd'})
    # we don't care about the order, so test using sets
    assert len(result) == 1
    assert set(result['region']) == {'LGd', 'LGd-co', 'LGd-sh'}


def test_gene_expression_with_mclass():
    filt, nodes = setup()
    nodes['mclass'] = ['L5_Pvalb'] * 5 + ['L23_EXC'] * 5 + ['L23_Pvalb'] * 5 + ['L6_Sst'] * 5
    assert filt._filters[terms.GENE_EXPRESSION]({terms.GENE_EXPRESSION: 'PV'}) == {
        'mclass': ['L5_Pvalb', 'L23_Pvalb']
    }
    assert filt._filters[terms.GENE_EXPRESSION]({terms.GENE_EXPRESSION: 'VIP'}) == {
        'mclass': []
    }


def test_spiking_class_based_on_etype():
    filt, nodes = setup()
    nodes['etype'] = ['cADpyr'] * 5 + ['cACint'] *5  + ['cNAC'] * 5 + ['bNAC'] * 5
    fs = filt._filters[terms.SPIKING_CLASS]({terms.SPIKING_CLASS: 'FS'})
    # the order is irrelevant
    assert len(fs) == 1
    assert set(fs['etype']) ==  {'bNAC', 'cNAC'}
    rs = filt._filters[terms.SPIKING_CLASS]({terms.SPIKING_CLASS: 'RS'})
    assert len(rs) == 1
    assert set(rs['etype']) ==  {'cADpyr', 'cACint'}


def test_synapse_class_translates_to_bluepy():
    filt, nodes = setup()
    nodes['synapse_class'] = ['INH'] * 10 + ['EXC'] * 10
    filt._filters[terms.SYNAPSE_CLASS]({terms.SYNAPSE_CLASS: 'INH'}) == {'synapse_class': 'EXC'}


def test_uses_mtype_resolution(monkeypatch):
    # mtype resolution is already handled in analysis-neuro
    # we just need to test that we use it.
    filt, nodes = setup()
    mocked = mock.Mock()
    input_mtypes = 'an mtype'
    def return_mock(mtypes):
        assert mtypes == input_mtypes
        return [mocked]
    monkeypatch.setattr(cells, 'resolve', return_mock)
    assert filt._filters[terms.MTYPE]({terms.MTYPE: input_mtypes}) == {'mtype': [mocked]}


def test_column_radius_takes_column_from_center_of_region():
    filt, nodes = setup()
    nodes.index = nodes.reset_index().assign(population='one').set_index(['population', 'node_id']).index
    filt._atlas._subregion_acronyms = lambda r: [r] # TODO: make unnecessary 
    dv_voxeldata = mock.Mock(lookup=mock.Mock(return_value=np.array([0, 1, 0])))
    filt._atlas._direction_vectors =  lambda: dv_voxeldata # TODO: make unneccessary
    nodes['region'] = 'VISp'
    nodes[['x', 'y', 'z']] = [[x, y, z] for x in range(5) for y in range(2) for z in range(2)]

    expected_node_ids = nodes[
        (nodes['x'] > 1) & (nodes['x'] < 3 )
    ].index.get_level_values(1)
    result = filt._filters[terms.COLUMN_RADIUS]({
        terms.COLUMN_RADIUS: 1,
        terms.REGION: 'VISp'
    })
 
    assert result == {'node_id': list(expected_node_ids), 'population': 'one'}


def test_column_radius_samples_multiple_columns():
    filt, nodes = setup()
    nodes.index = nodes.reset_index().assign(population='one').set_index(['population', 'node_id']).index
    filt._atlas._subregion_acronyms = lambda r: [r] # TODO: make unnecessary 
    dv_voxeldata = mock.Mock(lookup=mock.Mock(return_value=np.array([0, 1, 0])))
    filt._atlas._direction_vectors =  lambda: dv_voxeldata # TODO: make unneccessary
    nodes['region'] = 'VISp'
    nodes[['x', 'y', 'z']] = [[x, y, z] for x in range(5) for y in range(2) for z in range(2)]
    filt._rng = mock.Mock()
    filt._rng.integers = lambda max: 1
    assert filt({terms.REGION: 'VISp', terms.COLUMN_RADIUS: 1, 'column_num': 0}) == filt({
        terms.REGION: 'VISp', terms.COLUMN_RADIUS: 1, 
        'center_x': nodes.iloc[1]['x'],
        'center_y': nodes.iloc[1]['y'],
        'center_z': nodes.iloc[1]['z'],
    })
    filt._rng.integers = lambda max: 2
    # ensure calling the same column gives the same result
    assert filt({terms.REGION: 'VISp', terms.COLUMN_RADIUS: 1, 'column_num': 0}) == filt({
        terms.REGION: 'VISp', terms.COLUMN_RADIUS: 1, 
        'center_x': nodes.iloc[1]['x'],
        'center_y': nodes.iloc[1]['y'],
        'center_z': nodes.iloc[1]['z'],
    })
   
    # and different column_num gives new
    assert filt({terms.REGION: 'VISp', terms.COLUMN_RADIUS: 1, 'column_num': 1}) == filt({
        terms.REGION: 'VISp', terms.COLUMN_RADIUS: 1, 
        'center_x': nodes.iloc[2]['x'],
        'center_y': nodes.iloc[2]['y'],
        'center_z': nodes.iloc[2]['z'],
    })



def test_smizell_type():
    filt, nodes = setup()
    mclasses = (
        [f'L{l}_Sst' for l in ['23', '4', '5', '6']] +
        [f'L{l}_Pvalb' for l in ['23', '4', '5', '6']] +
        [f'L{l}_Vip' for l in ['1', '23', '4', '5', '6']] +
        [f'L{l}_Lamp5' for l in ['1', '23', '4', '5', '6']]
    )
    nodes['mclass'] = 'L23_EXC'
    nodes.iloc[:len(mclasses), -1] = mclasses
    sm_filt = filt._filters[terms.SMIZELL_TYPE]
    assert sm_filt({terms.SMIZELL_TYPE: 'DTC'}) == {
        'mclass': [f'L{l}_Sst' for l in ['23', '4', '5', '6']]}
    assert sm_filt({terms.SMIZELL_TYPE: 'PTC'}) == {
        'mclass': [f'L{l}_Pvalb' for l in ['23', '4', '5', '6']]}
    assert sm_filt({terms.SMIZELL_TYPE: 'ITC'}) == {
        'mclass': [f'L{l}_Vip' for l in ['1', '23', '4', '5', '6']]}
    assert sm_filt({terms.SMIZELL_TYPE: 'STC'}) == {
        'mclass': [f'L{l}_Lamp5' for l in ['1', '23', '4', '5', '6']]}
    assert sm_filt({terms.SMIZELL_TYPE: 'L2a'}) == {
        'mtype': ['L2_TPC:B']
    }
    assert sm_filt({terms.SMIZELL_TYPE: 'L6tall-a'}) == {
        'mtype': ['L6_TPC:A']
    }
    assert sm_filt({terms.SMIZELL_TYPE: 'L6short-a'}) == {
        'mtype': ['L6_UPC']
    }
    assert sm_filt({terms.SMIZELL_TYPE: 'L6tall-b'}) == {
        'mtype': ['L6_TPC:A']
    }
    assert sm_filt({terms.SMIZELL_TYPE: 'L6short-b'}) == {
        'mtype': ['L6_TPC:C', 'L6_IPC', 'L6_BPC']
    }
    assert sm_filt({terms.SMIZELL_TYPE: 'L6tall-c'}) == {
        'mtype': ['L6_TPC:A']
    }
    assert sm_filt({terms.SMIZELL_TYPE: 'L6wm'}) == {
        'mtype': ['None']
    }