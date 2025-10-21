from bluebrain_models import BBPCircuit
import analysis_neuro as an
from analysis_neuro import terms
from mock import MagicMock
import pandas as pd
import numpy as np

"""
def test_total_excitation_runs_simulation():
    model = BBPCircuit("/work/lnmc/visual_cortex/VISp/sonata/circuit_config.json")
    model.total_excitation(
        pd.DataFrame({
            an.terms.PRESYNAPTIC + an.terms.REGION: ['LGd'],
            an.terms.POSTSYNAPTIC + an.terms.REGION: ['VISp'],
            an.terms.RUNNING.
        })
)
"""


def test_connprob():

    mock = MagicMock()
    mock._num_pairs = lambda row: 20

    mock._get_connprob_and_ssize = lambda *a: BBPCircuit._get_connprob_and_ssize(mock, *a)

    mock.synapses.connections = lambda row: pd.Series({
        (0, 1): 2,
        (1, 2): 4
    })
    mock.cells.RADIUS_NO_EDGE_EFFECTS = 700
    result =    BBPCircuit.connection_probability(
        mock,
        pd.DataFrame({terms.REGION: ['VISp']})
    )
    expected =  pd.DataFrame({
        terms.REGION: ['VISp'],
        terms.COLUMN_RADIUS: 700,
        terms.CONNECTION_PROBABILITY: [0.1],
        terms.SAMPLE_SIZE: 20}
    )
    #import pdb; pdb.set_trace()
    pd.testing.assert_frame_equal(result, expected)


# TODO: this test is remarkably unclear
#  simplify it if at all possible
#  the best thing I can do is probably to make it less
#  dependent on mocking
# holy shit so dependent on mocking...
# need way to only mock circuit.nodes, circuit.edges...
def test_connprob_uses_multiple_columns():
    mock = MagicMock()

    columns = {
        0: [0, 1, 2], # 6 pairs
        1: [3, 4], # 2 pairs 
        2: [1, 2], # 2 pairs 
        3: [2, 4], # 2 pairs
        4: [1, 2, 3, 4] # 12 pairs
    }

    i = [0]
    def npairs(row):
        ncells = len(columns[i[0]])
        out = ncells * (ncells - 1)
        i[0] += 1
        return out

    conns = pd.Series({
        (1, 0): 1,
        (2, 0): 2,
        (3, 0): 3,
        (2, 4): 4,
        (4, 3): 6
    })
    mock.cells._columns_sample_area = 200000
    
    mock._num_pairs = npairs
    def mock_conn(row):
        nodes = columns[row['column_num']]
        return conns[np.logical_and(
            np.isin(conns.index.get_level_values(0), nodes),
            np.isin(conns.index.get_level_values(1), nodes)
        )]

    mock.synapses.connections = mock_conn

    mock._get_connprob_and_ssize = lambda *a: BBPCircuit._get_connprob_and_ssize(mock, *a)
    mock._random_column_center = lambda *a: BBPCircuit._random_column_center(mock, *a)
    mock._cell_positions = lambda *a: pd.DataFrame({'x': range(5), 'y': 0, 'z': 0})
    mock.cells.RADIUS_NO_EDGE_EFFECTS = 700

    result = BBPCircuit.connection_probability(
        mock,
        pd.DataFrame({
            terms.COLUMN_RADIUS: 125,
            terms.REGION: ['VISp']
        })
    )
    pd.testing.assert_frame_equal(
        result,
        pd.DataFrame({
            terms.COLUMN_RADIUS: 125,
            terms.REGION: ['VISp'],
            terms.CONNECTION_PROBABILITY: 6 / 24,
            terms.SAMPLE_SIZE: 24 
        })
    )
    return
