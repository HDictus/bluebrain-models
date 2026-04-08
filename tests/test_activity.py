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

    # should exclude node 4 because it is out of center
    cmodel = BBPCircuit(tmp_path / 'circuit_config.json', simulator='NEST')
    fr = cmodel.firing_rate(pd.DataFrame({
        terms.VISUAL_STIMULUS: 'gray',
        terms.VISUAL_STIMULUS +  terms.ANGLE_AZIMUTH: [pd.Interval(-120, 120)],
        terms.VISUAL_STIMULUS +  terms.ANGLE_ELEVATION: [pd.Interval(-60, 60)],
        terms.REGION: 'VISp'
    }))
    expected = pd.DataFrame({
            terms.CELL_ID: [('VISp_neurons', i) for i in range(4)],
            terms.FIRING_RATE: [2 / 2.5, 0, 4/2.5, 1/2.5],
            terms.VISUAL_STIMULUS: 'gray',
            terms.VISUAL_STIMULUS +  terms.ANGLE_AZIMUTH: [pd.Interval(-120, 120)] * 4,
            terms.VISUAL_STIMULUS +  terms.ANGLE_ELEVATION: [pd.Interval(-60, 60)] * 4,
            terms.REGION: 'VISp',
        })
    import pdb; pdb.set_trace()
    pd.testing.assert_frame_equal(fr, expected)
