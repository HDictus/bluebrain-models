import pandas as pd
from analysis_neuro import terminology as terms
import bluebrain_models.parameter_utils as parameter_utils


def test_pre_post_params():
    dat = pd.Series({
        terms.LAYER: 'L23',
        terms.REGION: 'VISp',
        terms.PRESYNAPTIC + terms.MTYPE: 'MC',
        terms.POSTSYNAPTIC + terms.MTYPE: 'PC'})
    pre, post = parameter_utils.pre_post_params(dat)

    pd.testing.assert_series_equal(
        pre,
        pd.Series({
            terms.MTYPE: 'MC',
            terms.LAYER: 'L23',
            terms.REGION: 'VISp'}))

    pd.testing.assert_series_equal(
        post,
        pd.Series({
            terms.MTYPE: 'PC',
            terms.LAYER: 'L23',
            terms.REGION: 'VISp'}))

def test_update_intersect_existing():
    prev = {'a': [1, 2, 3, 4],
            'b': [4, 5, 6],
            'c': 'a single value',
            'd': 'different single value'}
    assert (
        parameter_utils.update_intersect_existing(
            prev, {'a': [3, 4, 5],
                   'c': 'a single value',
                   'e': 'new value'}
        ) == {'a': [3, 4],
              'b': [4, 5, 6],
              'c': ['a single value'],
              'd': 'different single value',
              'e': 'new value'}
        )
    assert (
        parameter_utils.update_intersect_existing(
            prev, {'c': 'a different value'}
        ) == {'a': [1, 2, 3, 4],
              'b': [4, 5, 6],
              'c': [],
              'd': 'different single value'}
        )

    
