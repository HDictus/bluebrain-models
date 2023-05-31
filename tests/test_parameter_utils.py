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
            terms.LAYER: 'L23',
            terms.REGION: 'VISp',
            terms.MTYPE: 'MC'}))

    pd.testing.assert_series_equal(
        post,
        pd.Series({
            terms.LAYER: 'L23',
            terms.REGION: 'VISp',
            terms.MTYPE: 'PC'}))
