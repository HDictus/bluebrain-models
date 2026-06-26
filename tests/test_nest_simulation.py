import bluebrain_models.nest_simulations as test_module
from bluebrain_models.nest_simulations import NestSimulations
import pyrmv
import json
import pandas as pd
import numpy as np
import pytest as pyt


def setup(tmp_path):
    # TODO: the naming/writing conventions should be confined to a module. Refactor format_circuit for this?
    LGd = pd.DataFrame({'region': 'LGd', 'node_id': range(100)}).set_index('node_id')
    LGd.to_parquet(tmp_path / 'LGd.parquet')
    VISp = pd.DataFrame({'region': 'VISp', "node_id": range(200)}).set_index('node_id')
    VISp.to_parquet(tmp_path / 'VISp.parquet')
    conns = pd.DataFrame({'@source_node': range(100), '@target_node': range(0, 200, 2)})
    conns.to_parquet(tmp_path / "LGd__VISp__chemical_synapse.parquet")
    return LGd, VISp, conns


# TODO: make subset with not all edge pops
def test_nestsimulation_makes_subset(tmp_path, monkeypatch):
    sims = NestSimulations(tmp_path)
    (tmp_path / 'lgn').mkdir()
    LGd, VISp, conns = setup(tmp_path)

    sims.create_subset(
        [('VISp', id_) for id_ in range(50, 75, 1)]
        + [('LGd', id_) for id_ in range(100)],
        "VISp_small")
    subsetdir = (tmp_path / 'subsets' / 'VISp_small')
    assert subsetdir.exists()
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / 'VISp.parquet'), VISp.loc[range(50, 75, 1)]
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / "LGd.parquet"), LGd
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / "LGd__VISp__chemical_synapse.parquet"),
        conns[np.isin(conns['@target_node'], range(50, 75, 1))]
    )
    assert (subsetdir / 'lgn').readlink() == (tmp_path / 'lgn')
    
    called = [False]
    def check_launch(stimuli, circuit_dir=None, **kwargs):
        assert circuit_dir == subsetdir
        called[0] = True

    monkeypatch.setattr(sims, 'launch_simulation', check_launch)

    sims.simulate(pd.DataFrame({'a': [1]}), subset="VISp_small")
    assert called[0]


def test_subset_already_exists_ignore(tmp_path):
    sims = NestSimulations(tmp_path)
    LGd, VISp, conns = setup(tmp_path)

    sims.create_subset(
        [('VISp', id_) for id_ in range(50, 75, 1)]
        + [('LGd', id_) for id_ in range(100)],
        "VISp_small")
    
    subsetdir = sims.create_subset(
        [('VISp', id_) for id_ in range(50, 75, 1)]
        + [('LGd', id_) for id_ in range(100)],
        "VISp_small")
    # still uses the old subset
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / 'VISp.parquet'), VISp.loc[range(50, 75, 1)]
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / "LGd.parquet"), LGd
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / "LGd__VISp__chemical_synapse.parquet"),
        conns[np.isin(conns['@target_node'], range(50, 75, 1))]
    )
    with pyt.raises(ValueError):
        sims.create_subset(
            [('VISp', id_) for id_ in range(50, 60, 1)]
            + [('LGd', id_) for id_ in range(100)],
            "VISp_small"
        )

    
def test_simulate_nonexistent_subset(tmp_path):
    sims = NestSimulations(tmp_path)
    LGd, VISp, conns = setup(tmp_path)
    with pyt.raises(IOError):
        sims.simulate(pd.DataFrame({'a': [1]}), subset="does not exist")


def test_subset_missing_edgepop(tmp_path):
    sims = NestSimulations(tmp_path)
    LGd, VISp, conns = setup(tmp_path)
    local = pd.DataFrame({'@source_node': range(200), '@target_node': range(200)})
    local.to_parquet("VISp__VISp__chemical_synapse.parquet")
    subset_dir = sims.create_subset(
        [('VISp', id_) for id_ in range(50, 60, 1)]
        + [('LGd', id_) for id_ in range(100)],
        "thalamocortical",
        exclude_edgepops=('VISp', 'VISp')
    )
    assert not (subset_dir / "VISp__VISp__chemical_synapse.parquet").exists()


def test_launches_sim(tmp_path, monkeypatch):
    # use monkeypatch on subprocess.run and check the resulting command.
    
    sims = NestSimulations(tmp_path)
    (tmp_path / 'lgn').mkdir()
    stimulus = {
        pyrmv.terms.VISUAL_STIMULUS: 'sinusoidal grating',
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.STIM_ORIENTATION: 0,
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.ANGLE_AZIMUTH: pd.Interval(-50, 50),
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.ANGLE_ELEVATION: pd.Interval(-20, 20),
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.SPATIAL_FREQUENCY: 0.5,
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.TEMPORAL_FREQUENCY: 5.,
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.CONTRAST: 1.
    }

    sims.SIMULATION_SCRIPTS_DIR = tmp_path
    expected_sim_path = (
        tmp_path / 'simulations' / 'drifting_grating'
        / 'ori0.0_sf0.5_tf5.0_cont1.0_dims240x120' / 'trial0'
    )
    expected_lgn_sim_path = (
        tmp_path / 'lgn' / 'simulations' / 'drifting_grating'
        / 'ori0.0_sf0.5_tf5.0_cont1.0_dims240x120' / 'trial0'
    )
    expectation = [
        'bash', str(tmp_path / 'simulate.bash'),
        str(tmp_path), str(expected_sim_path), str(expected_lgn_sim_path),
        '--start_time', '500',
        '--end_time', '3000',
        '--frame_rate', '500',
        '--angle_azimuth', '240',
        '--angle_elevation', '120',
        '--horizontal_resolution', '240',
        '--vertical_resolution', '120',
        '--visual_stimulus', 'drifting grating',
        '--drift_speed', '0.01',
        '--spatial_frequency', '0.5',
        '--orientation', '0.0',
        '--contrast', '1.0'
    ]
    
    called = [False]
    def mock_run(cmd, check=False):
        assert cmd == expectation
        called[0] = True
    
    monkeypatch.setattr(test_module.subprocess, 'run', mock_run)
    sims.launch_simulation(stimulus, circuit_dir=tmp_path, trial_num=0)
    assert called[0]

  
# TODO: this test is awfully long, this suggests it can be broken down to smaller chunks
def test_launches_with_voltage_clamp(tmp_path, monkeypatch):
    # use monkeypatch on subprocess.run and check the resulting command.
    sims = NestSimulations(tmp_path)
    (tmp_path / 'lgn').mkdir()
    stimulus = pd.DataFrame({
        pyrmv.terms.VISUAL_STIMULUS: 'sinusoidal grating',
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.STIM_ORIENTATION: [0, 45],
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.ANGLE_AZIMUTH: pd.Interval(-50, 50),
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.ANGLE_ELEVATION: pd.Interval(-20, 20),
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.SPATIAL_FREQUENCY: 0.5,
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.TEMPORAL_FREQUENCY: 5.,
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.CONTRAST: 1.,
    })

    sims.SIMULATION_SCRIPTS_DIR = tmp_path
    expected_sim_path = (
        tmp_path / 'simulations' / 'vclamp-70mV' / 'drifting_grating'
        / 'ori0.0_sf0.5_tf5.0_cont1.0_dims240x120' / 'trial0'
    )
    expected_lgn_sim_path = (
        tmp_path / 'lgn' / 'simulations' / 'drifting_grating'
        / 'ori0.0_sf0.5_tf5.0_cont1.0_dims240x120' / 'trial0'
    )
    
    expectation = [
        'bash', str(tmp_path / 'simulate.bash'),
        str(tmp_path), str(expected_sim_path), str(expected_lgn_sim_path),
        '--start_time', '500',
        '--end_time', '3000',
        '--frame_rate', '500',
        '--angle_azimuth', '240',
        '--angle_elevation', '120',
        '--horizontal_resolution', '240',
        '--vertical_resolution', '120',
        '--visual_stimulus', 'drifting grating',
        '--drift_speed', '0.01',
        '--spatial_frequency', '0.5',
        '--orientation', '0.0',
        '--contrast', '1.0',
    ]
    expected_sim2_path = (
        tmp_path / 'simulations' /'vclamp-70mV' / 'drifting_grating'
        / 'ori45.0_sf0.5_tf5.0_cont1.0_dims240x120' / 'trial0'
    )
    
    expected_lgn_sim2_path = (
        tmp_path / 'lgn' / 'simulations' / 'drifting_grating'
        / 'ori45.0_sf0.5_tf5.0_cont1.0_dims240x120' / 'trial0'
    )
    # TODO: I think it may be better to just write the simulation parameters to a .json
    #   and pass that to the script... bluebrain made me allergic for config files
    #   but there is a reason we relied on them so heavliy
    expectation2 = [
        'bash', str(tmp_path / 'simulate.bash'),
        str(tmp_path), str(expected_sim2_path), str(expected_lgn_sim2_path),
        '--start_time', '500',
        '--end_time', '3000',
        '--frame_rate', '500',
        '--angle_azimuth', '240',
        '--angle_elevation', '120',
        '--horizontal_resolution', '240',
        '--vertical_resolution', '120',
        '--visual_stimulus', 'drifting grating',
        '--drift_speed', '0.01',
        '--spatial_frequency', '0.5',
        '--orientation', '45.0',
        '--contrast', '1.0',
    ]

    called = [0]
    def mock_run(cmd, check=False):
        called[0] += 1
        print(called[0])
        if called[0] == 1:
            assert cmd == expectation
        else:
            assert cmd == expectation2

    monkeypatch.setattr(test_module.subprocess, 'run', mock_run)
    with pyt.raises(NotImplementedError) as nie:
        paths = sims({
            **stimulus,
            pyrmv.terms.VOLTAGE_CLAMP: -70,
            pyrmv.terms.REGION: 'VISp'})
    assert "silenced" in str(nie.value)
    called[0] = 0
    paths = sims({
        **stimulus,
        pyrmv.terms.VOLTAGE_CLAMP: -70,
        pyrmv.terms.SILENCED + pyrmv.terms.REGION: 'VISp',
        pyrmv.terms.REGION: 'VISp'})

    pd.testing.assert_frame_equal(
        paths.sort_index(axis=1),
        stimulus.assign(path=[expected_sim_path, expected_sim2_path], 
                        **{
                            **stimulus,
                            pyrmv.terms.VOLTAGE_CLAMP: -70, 
                            pyrmv.terms.SILENCED + pyrmv.terms.REGION: 'VISp',
                            pyrmv.terms.REGION: 'VISp'
                        }).sort_index(axis=1)
    )
    inp = json.loads((expected_sim_path / 'methods.json').read_text())
    exp = [
        {'type': 'voltage_clamp', 'voltage': -70, 'nodes': {'region': 'VISp'}}
    ]
    assert inp == exp
    assert called[0] == 2


# TODO: simulation format, like nest-version formats, should be in its own module
# things like measurements.parquet
def test_read_soma_current(tmp_path):
    simpath = tmp_path / 'simulations' / 'my_sim' 
    simpath.mkdir(parents=True)
    current_df = pd.DataFrame({
        'V_m': -70,
        'node_id': [0] * 200 +  [1] * 200 +  [2] * 200,
        'population': 'VISp_neurons',
        'I': [1.] * 200 + [2.] * 200 + [3.] * 200,
        'times': list(range(400, 600)) * 3
    })
    current_df['g_1'] = (current_df['I'] / -70) * 1000 # nA / mV = mS -> nS
    current_df['g_2'] = 0
    current_df.to_parquet(simpath / 'measurements.parquet')
    
    sims = NestSimulations(tmp_path)
    current = sims.read_soma_current(pd.DataFrame({'path': [simpath], 'param': 'a'}))
    current_df_during_stim = current_df[current_df['times'] > 500]
    pd.testing.assert_frame_equal(
        current,
        pd.DataFrame({
            pyrmv.terms.CELL_ID: [('VISp_neurons', nid) for nid in current_df_during_stim['node_id']],
            pyrmv.terms.SOMATIC_CURRENT: current_df_during_stim['I'],
            'time': current_df_during_stim['times'],
            'path': simpath,
            'param': 'a'
        })
    )
  

# TODO: Is automating simulations like this tricky because of the framework?
#   or is it just tricky in general



def test_launches_gray(tmp_path, monkeypatch):
    # use monkeypatch on subprocess.run and check the resulting command.
    
    sims = NestSimulations(tmp_path)
    (tmp_path / 'lgn').mkdir()
    stimulus = {
        pyrmv.terms.VISUAL_STIMULUS: 'gray',
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.ANGLE_AZIMUTH: pd.Interval(-50, 50),
        pyrmv.terms.VISUAL_STIMULUS + pyrmv.terms.ANGLE_ELEVATION: pd.Interval(-20, 20),
        pyrmv.terms.REGION: 'VISp',
    }

    sims.SIMULATION_SCRIPTS_DIR = tmp_path
    expected_sim_path = (
        tmp_path / 'simulations' / 'gray' / 'dims240x120' / 'trial0'
    )
    expected_lgn_sim_path = (
        tmp_path / 'lgn' / 'simulations' / 'gray' / 'dims240x120'/ 'trial0'
    )
    expectation = [
        'bash', str(tmp_path / 'simulate.bash'),
        str(tmp_path), str(expected_sim_path), str(expected_lgn_sim_path),
        '--start_time', '3000',
        '--end_time', '3000',
        '--frame_rate', '500',
        '--angle_azimuth', '240',
        '--angle_elevation', '120',
        '--horizontal_resolution', '240',
        '--vertical_resolution', '120',
        '--visual_stimulus', 'drifting grating',
        '--drift_speed', '0.25',
        '--spatial_frequency', '0.04',
        '--orientation', '0.0',
        '--contrast', '1.0'
    ]
    
    called = [False]
    def mock_run(cmd, check=False):
        assert cmd == expectation
        called[0] = True
    
    monkeypatch.setattr(test_module.subprocess, 'run', mock_run)
    sims.launch_simulation(stimulus, circuit_dir=tmp_path, trial_num=0)
    assert called[0]
    assert json.loads((expected_sim_path / 'methods.json').read_text())==[{
        'type': 'measure',
        'vars': ['V_m', 'I'],
        'nodes': {'region': 'VISp'}
    }]
    

