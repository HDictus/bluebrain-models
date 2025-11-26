from bluebrain_models import BBPCircuit
from analysis_neuro import terms
import sonata_writer
import pandas as pd
from pathlib import Path


def mockNestVISp(temp_dir):
    nodes = {
        'VISp_neurons': pd.DataFrame({
            'mtype': ['L2_TPC:A', 'L3_TPC:A', 'L4_UPC', 'L4_LBC'],
            'mclass': ['L23_EXC', 'L23_EXC', 'L4_EXC', 'L4_Pvalb'],
            'layer': ['2', '3', '4', '4'],
            'region': 'VISp',
            'node_id': range(4)
        }).set_index('node_id'),
        'LGd_neurons': pd.DataFrame({
            'region': ['LGd-sh', 'LGd-co', 'LGd-co'],
            'node_id': range(3)
        })
    }
    edges = {
        ('LGd_neurons', 'VISp_neurons'): pd.DataFrame({
            'weight': [1, 1, 1, 1],
            '@source_node': [0, 1, 2, 2],
            '@target_node': [0, 2, 2, 3]
        }),
        ('VISp_neurons', 'VISp_neurons'): pd.DataFrame({
            'weight': [1, 1,  1, 1,  1,  1, 1],
            '@source_node': [0, 0, 1, 1, 2, 3, 3],
            '@target_node': [1, 3, 0, 3, 0, 2, 1]
        })
    }
    sonata_writer.write_circuit(
        {**nodes, **edges},
        temp_dir, 
        {}, 
        atlas=str(Path(__file__).parent / 'test_atlas_100um')
    )


def test_connprob(tmp_path):
    mockNestVISp(tmp_path)
    model = BBPCircuit(tmp_path / 'circuit_config.json')

    # check works for whole-region constraints
    parameters = pd.DataFrame({
        terms.LAYER: ['L23']
    })
    cprob = model.connection_probability(parameters)
    pd.testing.assert_frame_equal(
        cprob,
        pd.DataFrame({
            terms.LAYER: ['L23'],
            terms.CONNECTION_PROBABILITY: 1.0,
            terms.SAMPLE_SIZE: 2
        })
    )
    parameters = pd.DataFrame({
        terms.REGION: ['VISp']
    })
    cprob = model.connection_probability(parameters)
    pd.testing.assert_frame_equal(
        cprob,
        pd.DataFrame({
            terms.REGION: ['VISp'],
            terms.CONNECTION_PROBABILITY: 7/12,
            terms.SAMPLE_SIZE: 12
        })
    )

    # check works for pre and post params
    expected = pd.DataFrame({
        terms.PRESYNAPTIC + terms.LAYER: 'L3',
        terms.POSTSYNAPTIC + terms.LAYER: ['L4'],
        terms.CONNECTION_PROBABILITY: 0.5,
        terms.SAMPLE_SIZE: 2,
    })

    pd.testing.assert_frame_equal(
        expected,
        model.connection_probability(expected[[
            terms.PRESYNAPTIC + terms.LAYER,
            terms.POSTSYNAPTIC + terms.LAYER
        ]])
    )

    # and that it works across populations
    expected = pd.DataFrame({
        terms.PRESYNAPTIC + terms.REGION: 'LGd',
        terms.POSTSYNAPTIC + terms.REGION: 'VISp',
        terms.POSTSYNAPTIC + terms.MTYPE: ['PC', 'LBC'],
        terms.CONNECTION_PROBABILITY: [1/3, 1/3],
        terms.SAMPLE_SIZE: [9, 3],
    })
    # beware: it currently swaps the order of parameters
    result = model.connection_probability(expected[[
            terms.PRESYNAPTIC + terms.REGION,
            terms.POSTSYNAPTIC + terms.REGION,
            terms.POSTSYNAPTIC + terms.MTYPE
        ]])

    pd.testing.assert_frame_equal(
        expected.sort_values([
            terms.PRESYNAPTIC + terms.REGION,
            terms.POSTSYNAPTIC + terms.REGION,
            terms.POSTSYNAPTIC + terms.MTYPE
        ]).reset_index(drop=True),
        result.sort_values([
            terms.PRESYNAPTIC + terms.REGION,
            terms.POSTSYNAPTIC + terms.REGION,
            terms.POSTSYNAPTIC + terms.MTYPE
        ]).reset_index(drop=True)
    )


def test_fraction_innervated(tmp_path):
    mockNestVISp(tmp_path)
    model = BBPCircuit(tmp_path / 'circuit_config.json')
    model._issmall = True

    expected = pd.DataFrame({
        terms.POSTSYNAPTIC + terms.MTYPE: 'L3_TPC:A',
        terms.PRESYNAPTIC + terms.REGION: 'LGd',
        terms.FRACTION_INNERVATED: 0.,
        terms.SAMPLE_SIZE: [1]
    })
    parameters = pd.DataFrame({
        terms.POSTSYNAPTIC + terms.MTYPE: 'L3_TPC:A',
        terms.PRESYNAPTIC + terms.REGION: ['LGd'],
    })

    pd.testing.assert_frame_equal(
        model.fraction_innervated(parameters).sort_index(axis=1),
        expected.sort_index(axis=1)
    )

    expected = pd.DataFrame({
        terms.POSTSYNAPTIC + terms.LAYER: 'L23',
        terms.PRESYNAPTIC + terms.LAYER: 'L4',
        terms.PRESYNAPTIC + terms.MTYPE: 'PC',
        terms.FRACTION_INNERVATED: 0.5,
        terms.SAMPLE_SIZE: [2]
    })
    parameters =  pd.DataFrame({
        terms.POSTSYNAPTIC + terms.LAYER: 'L23',
        terms.PRESYNAPTIC + terms.LAYER: ['L4'],
        terms.PRESYNAPTIC + terms.MTYPE: 'PC',
    })

    pd.testing.assert_frame_equal(
        model.fraction_innervated(parameters).sort_index(axis=1),
        expected.sort_index(axis=1)
    )

    # test working across different edge populations
    expected = pd.DataFrame({
        terms.PRESYNAPTIC + terms.REGION: ['LGd', 'VISp'],
        terms.POSTSYNAPTIC + terms.REGION: ['VISp', 'VISp'],
        terms.FRACTION_INNERVATED: [3/4, 1.0],
        terms.SAMPLE_SIZE: [4, 4]
    })
    parameters =pd.DataFrame({
        terms.PRESYNAPTIC + terms.REGION: ['LGd', 'VISp'],
        terms.POSTSYNAPTIC + terms.REGION: ['VISp', 'VISp']
    })
    pd.testing.assert_frame_equal(
        model.fraction_innervated(parameters).sort_index(axis=1),
        expected.sort_index(axis=1)
    )

def test_relative_excitation(tmp_path):
    mockNestVISp(tmp_path)
    model = BBPCircuit(tmp_path / 'circuit_config.json')
    model._issmall = True

    expected = pd.DataFrame({
        terms.PRESYNAPTIC + terms.REGION: 'LGd',
        terms.POSTSYNAPTIC + terms.REGION: 'VISp',
        terms.POSTSYNAPTIC + terms.LAYER: ['L23' , 'L4', 'L4'],
        terms.RELATIVE_TO + terms.PRESYNAPTIC + terms.REGION: 'LGd',
        terms.RELATIVE_TO + terms.POSTSYNAPTIC + terms.REGION: 'VISp',
        terms.RELATIVE_TO + terms.POSTSYNAPTIC + terms.LAYER: 'L4',
        terms.POSTSYNAPTIC + terms.CELL_ID: [3, 5, 6], 
        terms.RELATIVE_EXCITATION: [1/1.5, 2/1.5, 1/1.5],
    })

    parameters = pd.DataFrame({
        terms.PRESYNAPTIC + terms.REGION: 'LGd',
        terms.POSTSYNAPTIC + terms.REGION: 'VISp',
        terms.POSTSYNAPTIC + terms.LAYER: ['L23' , 'L4'],
        terms.RELATIVE_TO + terms.PRESYNAPTIC + terms.REGION: 'LGd',
        terms.RELATIVE_TO + terms.POSTSYNAPTIC + terms.REGION: 'VISp',
        terms.RELATIVE_TO + terms.POSTSYNAPTIC + terms.LAYER: 'L4'
    })

    pd.testing.assert_frame_equal(
        model.relative_excitation(parameters),
        expected
    )