import pandas as pd
import sonata_writer
from analysis_neuro import terms
from bluebrain_models import BBPCircuit
from pathlib import Path

def mockNestVISp(temp_dir):
    nodes = {
        'VISp_neurons': pd.DataFrame({
            'mtype': ['L2_TPC:A', 'L3_TPC:A', 'L4_UPC', 'L4_LBC', 'L5_TPC:A'],
            'mclass': ['L23_EXC', 'L23_EXC', 'L4_EXC', 'L4_Pvalb', 'L5_EXC'],
            'layer': ['2', '3', '4', '4', '5'],
            'region': 'VISp',
            'node_id': range(5)
        }).set_index('node_id'),
        'LGd_neurons': pd.DataFrame({
            'region': ['LGd-sh', 'LGd-co', 'LGd-co'],
            'node_id': range(3)
        })
    }
    sonata_writer.write_circuit(
        {**nodes},
        temp_dir, 
        {'SM-center-300um': {'population': 'VISp_neurons', 'node_id': [0, 1, 2, 3]}}, 
        atlas=str(Path(__file__).parent / 'test_atlas_100um')
    )

    (temp_dir / 'lgn').mkdir()

def write_sim(directory, spikes):
    directory.mkdir(parents=True)
    spikes.to_parquet(directory / 'output_spikes.parquet')



def test_spont_firing_rate(tmp_path):
    mockNestVISp(tmp_path)
    write_sim(
        tmp_path / 'simulations' / 'gray/dims240x120/trial0',
        pd.DataFrame({
            'population': 'VISp_neurons',
            'node_ids': [0, 0, 0, 0,
                         2, 2, 2, 2,
                         3, 3, 3, 3,
                         4,],
            'timestamps': [10, 20, 1000, 2000,
                           1000, 1230, 1300, 2000,
                           10, 20, 30, 501,
                           1000]
        })
    )
    write_sim(
        tmp_path / 'simulations' / 'gray/dims240x120/trial1',
        pd.DataFrame({
            'population': 'VISp_neurons',
            'node_ids': [],
            'timestamps': []
        })
    )
    write_sim(
        tmp_path / 'simulations' / 'gray/dims240x120/trial2',
        pd.DataFrame({
            'population': 'VISp_neurons',
            'node_ids': [0, 0, 0, 0, 0],
            'timestamps': [10, 20, 1000, 1500, 2000]
        })
    )
    write_sim(
        tmp_path / 'simulations' / 'gray/dims240x120/trial3',
        pd.DataFrame({
            'population': 'VISp_neurons',
            'node_ids': [1, 1],
            'timestamps': [1000, 1100]
        })
    )


    cmodel = BBPCircuit(tmp_path / 'circuit_config.json', simulator='NEST')
    fr = cmodel.firing_rate(pd.DataFrame({
        terms.VISUAL_STIMULUS: 'gray',
        terms.VISUAL_STIMULUS +  terms.ANGLE_AZIMUTH: [pd.Interval(-120, 120)],
        terms.VISUAL_STIMULUS +  terms.ANGLE_ELEVATION: [pd.Interval(-60, 60)],
        terms.REGION: 'VISp'
    }))
    # should exclude node 4 because it is out of center
    # should include 4 trials
    expected = pd.DataFrame({
            terms.CELL_ID: cmodel._to_universal([('VISp_neurons', i) for i in range(4)] * 4),
            terms.FIRING_RATE: [2 / 2.5, 0, 4/2.5, 1/2.5] + [0, 0, 0, 0] + [3/2.5, 0, 0, 0] + [0, 2/2.5, 0, 0],
            terms.VISUAL_STIMULUS: 'gray',
            terms.VISUAL_STIMULUS +  terms.ANGLE_AZIMUTH: [pd.Interval(-120, 120)] * 16,
            terms.VISUAL_STIMULUS +  terms.ANGLE_ELEVATION: [pd.Interval(-60, 60)] * 16,
            terms.REGION: 'VISp',
        })
    pd.testing.assert_frame_equal(fr, expected)
    # test that other cell types are respected
    layerwise_fr = cmodel.firing_rate(pd.DataFrame({
        terms.VISUAL_STIMULUS: 'gray',
        terms.VISUAL_STIMULUS +  terms.ANGLE_AZIMUTH: [pd.Interval(-120, 120)] * 2,
        terms.VISUAL_STIMULUS +  terms.ANGLE_ELEVATION: [pd.Interval(-60, 60)] * 2,
        terms.REGION: 'VISp',
        terms.LAYER: ['L2', 'L4']
    }))

    layerwise_expected = pd.DataFrame({
        terms.CELL_ID: cmodel._to_universal([('VISp_neurons', i) for i in [0] * 4 + [2, 3]*4]),
        terms.FIRING_RATE: [2 / 2.5, 0, 3/2.5, 0] +  [4/2.5, 1/2.5, 0, 0, 0, 0, 0, 0],
        terms.VISUAL_STIMULUS: 'gray',
        terms.VISUAL_STIMULUS +  terms.ANGLE_AZIMUTH: [pd.Interval(-120, 120)] * 12,
        terms.VISUAL_STIMULUS +  terms.ANGLE_ELEVATION: [pd.Interval(-60, 60)] * 12,
        terms.REGION: 'VISp',
        terms.LAYER: ['L2'] * 4  + ['L4'] * 8,
    })
    pd.testing.assert_frame_equal(layerwise_fr, layerwise_expected)


def test_firing_rate_multiple_stimuli(tmp_path):
    mockNestVISp(tmp_path)
    for trialnum in range(10):
        for ori in [0.0, 45.0]:
            write_sim(
                tmp_path / 'simulations' / f'drifting_grating/ori{ori}_sf0.5_tf5.0_cont1.0_dims240x120/trial{trialnum}',
                pd.DataFrame({
                    'population': 'VISp_neurons',
                    'node_ids': [
                        0, 0, 0, 0,
                        2, 2, 2, 2,
                        3, 3, 3, 3,
                        4
                    ],
                    'timestamps': [
                        10, 20, 1000, 2000,
                        1000, 1230, 1300, 2000,
                        10, 20, 30, 501,
                        1000
                    ]
                })
            )
    cmodel = BBPCircuit(tmp_path / 'circuit_config.json', simulator='NEST')
    params = pd.DataFrame({
        terms.VISUAL_STIMULUS: 'sinusoidal grating',
        terms.VISUAL_STIMULUS + terms.STIM_ORIENTATION: [0, 45],
        terms.VISUAL_STIMULUS + terms.ANGLE_AZIMUTH: [pd.Interval(-120, 120)] * 2,
        terms.VISUAL_STIMULUS + terms.ANGLE_ELEVATION: [pd.Interval(-60, 60)] * 2,
        terms.VISUAL_STIMULUS + terms.SPATIAL_FREQUENCY: 0.5,
        terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY: 5.,
        terms.VISUAL_STIMULUS + terms.CONTRAST: 1.,
        terms.REGION: 'VISp'
    })
    expected = pd.DataFrame({
        terms.CELL_ID: cmodel._to_universal([('VISp_neurons', i) for i in range(4)] * 20),
        terms.FIRING_RATE: [2 / 2.5, 0, 4/2.5, 1/2.5] * 20,
        terms.VISUAL_STIMULUS: 'sinusoidal grating',
        terms.VISUAL_STIMULUS + terms.STIM_ORIENTATION: [0] * 40 + [45] * 40,
        terms.VISUAL_STIMULUS + terms.ANGLE_AZIMUTH: [pd.Interval(-120, 120)] * 80,
        terms.VISUAL_STIMULUS + terms.ANGLE_ELEVATION: [pd.Interval(-60, 60)] * 80,
        terms.VISUAL_STIMULUS + terms.SPATIAL_FREQUENCY: 0.5,
        terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY: 5.,
        terms.VISUAL_STIMULUS + terms.CONTRAST: 1.,
        terms.REGION: 'VISp'
    })
    fr = cmodel.firing_rate(params)

    pd.testing.assert_frame_equal(fr, expected)