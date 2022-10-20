from pathlib import Path
from analysis_neuro.io import load_result
from analysis_neuro.testing import assert_results_equal
from tempfile import TemporaryDirectory
import visual_cortex as vc

datapath = Path(__file__).parent / 'previous_results'

def integration_test(models, analyses):
    for analysis in analyses:
        for model in models:
            new = analysis(model)
            from analysis_neuro.io import save_result
            previous = load_result(datapath / model.label / analysis.__name__)
            assert_results_equal(new, previous)

def test_visual_cortex():
    integration_test(vc.models, vc.analyses)
