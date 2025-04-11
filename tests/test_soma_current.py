from bluebrain_models import BBPCircuit, soma_current, nest_simulations
import mock
from analysis_neuro import terms, Assumption
import pandas as pd
import pytest as pyt
import subprocess


@pyt.mark.xfail
def test_soma_current(tmp_path, monkeypatch):
    """Currently the BBPCircuit object is just awkward to test.
    
    This is because it uses bluebrain SONATA file formats.
    Instead, I should replace components with testable ones based on
    .parquet files.
    
    For now, the integration tests will have to suffice for measurement functions.
    """
    model = BBPCircuit(tmp_path / 'circuit_config.json')
    model.simulations = mock.Mock()
    result = model.soma_current(
        pd.DataFrame({
            terms.STIMULUS: pd.DataFrame({
                terms.VISUAL_STIMULUS: ['drifting grating']
            }).pointer,
            terms.LAYER: 'L23',
            terms.SYNAPSE_CLASS: ['EXC', 'INH']
        })
    )
    assert model.simulations.calls


def test_measure_soma_current(tmp_path):
    model = mock.Mock()
    parameters = pd.DataFrame({
        terms.STIMULUS: pd.DataFrame({
            terms.VISUAL_STIMULUS: ['drifting grating']
        }).pointer(),
        terms.LAYER: 'L23',
        terms.REGION: 'VISp',
        terms.VOLTAGE_CLAMP: -70,
        terms.SYNAPSE_CLASS: ['EXC', 'INH'],
        terms.SILENCED + terms.REGION: 'VISp'
    })
    mock_sim_paths = mock.Mock()
    model.simulations = mock.Mock(return_value=mock_sim_paths)
    def mock_read_soma_current(a):
        assert a == mock_sim_paths
        return pd.DataFrame({
            terms.SOMATIC_CURRENT: [100] * 10,
            terms.CELL_ID: [('VISp', 0)] * 5 + [('VISp', 1)] * 5,
            'time': range(500, 510)
        })

    model.simulations.read_soma_current = mock_read_soma_current
    model.cells = lambda x: {
        (x[terms.REGION], 
         (0 if x[terms.SYNAPSE_CLASS] == 'EXC' else 1))
    }
    
    result = soma_current.measure_soma_current(model, parameters)
    assert all(result[terms.SOMATIC_CURRENT] == 100)
    assert list(result.index) == [('VISp', 0), ('VISp', 1)]
    

