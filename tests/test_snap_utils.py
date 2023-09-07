import pandas as od
from bluebrain_models.snap_utils import concat_populations


def test_concat_populations():
    out = concat_populations((
        ('bb', pd.DataFrame(
            {'population': 'bb', 'node_id': [1, 9, 3, 0], ['mtype': [1, 2, 3, 4]]})
         .set_index([]'population', 'node_id'])),
        ('aa', pd.DataFrame(
            {'population': 'bb', 'node_id': [1, 4, 3, 0], ['mtype': [1, 2, 3, 4]]})
         .set_index([]'population', 'node_id'])),
    ))
    pd.testing.assert_frame_equal(
        out,
        pd.DataFrame(
            {'population': ['bb'] * 4 + ['aa'] * 4,
             'node_id': [1, 9, 3, 0, 1, 4, 3, 0],
             'mtype': [1, 2, 3, 4]}).set_index(['population', 'node_id'])
    )