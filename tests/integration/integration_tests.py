from pathlib import Path

from bluebrain_models.model_validations import visual_cortex

from pytest import mark
from analysis_neuro.io import save_result
from analysis_neuro.io import load_result
from analysis_neuro.testing import assert_results_equal


datapath = Path(__file__).parent / "previous_results"


def compare_results(validation, model, interactive=False):
    new = validation(model)
    prevpath = datapath / model.label / validation.__name__
    previous = load_result(prevpath)
    if interactive:
        try:
            assert_results_equal(new, previous)
        except AssertionError as ae:
            testpath = prevpath / 'new'
            save_result(new, testpath / "new_result")
            save_result(previous, testpath /" prev_result")
            print(f"compare results in \n{prevpath.resolve()}\n"
                  f"And\n{testpath.resolve()}\n\n."
                  "If the new result is preferred, "
                  f"move the new result to \n{prevpath.resolve()}\n")
            raise ae.value


model_scopes = [
    (model, validation)
    for model in visual_cortex.models for validation in visual_cortex.validations]


@mark.parametrize('model,validation', model_scopes)
def test_model_validation(model, validation):
    compare_results(validation, model)

