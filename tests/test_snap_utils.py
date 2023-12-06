import pandas as pd
import pytest
from bluebrain_models.snap_utils import concat_populations


def test_concat_populations():

    iterator = (
        ('bb', pd.DataFrame(
            {'population': 'bb', 'node_id': [1, 9, 3, 0], 'mtype': [1, 2, 3, 4]})
         .set_index(['population', 'node_id'])),
        ('aa', pd.DataFrame(
            {'population': 'aa', 'node_id': [1, 4, 3, 0], 'mtype': [1, 2, 3, 4]})
         .set_index(['population', 'node_id'])),
    )
    out = concat_populations(lambda onearg, properties: iterator, {}, properties=['population', 'node_id', 'mtype'])
    pd.testing.assert_frame_equal(
        out,
        pd.DataFrame(
            {'population': ['bb'] * 4 + ['aa'] * 4,
             'node_id': [1, 9, 3, 0, 1, 4, 3, 0],
             'mtype': [1, 2, 3, 4] * 2}).set_index(['population', 'node_id'])
    )


def test_concat_populations_ignore_missing():
    dfgen = (
        ("pop1", pd.DataFrame(
            {'population': 'pop1', 'node_id': [0, 1, 2], 'mtype': [1, 2, 3]})
         .set_index(['population', 'node_id'])),
        ('pop2', pd.DataFrame(
            {'population': 'pop2', 'node_id': [0, 1, 2]})
         .set_index(['population', 'node_id']))
    )
    out = concat_populations(lambda onearg, properties: dfgen, {}, properties=['population', 'node_id', 'mtype'])
    pd.testing.assert_frame_equal(out, dfgen[0][1])
    
    out = concat_populations(lambda onearg, properties: dfgen, {}, properties=['population', 'node_id', 'mtype'], dropna=False)
    pd.testing.assert_frame_equal(out, pd.concat([dfgen[0][1], dfgen[1][1]]))


def test_concat_populations_differing_columns():
    dfgen = (
        ("pop1", pd.DataFrame(
            {'population': 'pop1', 'node_id': [0, 1, 2], 'a field': [1, 2, 3]})
         .set_index(['population', 'node_id'])),
        ('pop2', pd.DataFrame(
            {'population': 'pop2', 'node_id': [0, 1, 2], 'a different field': [1, 2, 1]})
         .set_index(['population', 'node_id']))
    )
    with pytest.raises(ValueError) as ve:
        out = concat_populations(lambda onearg, properties: dfgen, {}, properties=['population', 'node_id', 'a field', 'a different field'])
        assert "no columns in common" in ve.value
        

def test_concat_populations_all_empty():
    out = concat_populations(lambda onearg, properties: [], {}, properties=['a', 'b'])
    pd.testing.assert_frame_equal(out, pd.DataFrame(columns=['a', 'b']))