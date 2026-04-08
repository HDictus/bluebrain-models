from pathlib import Path
import matplotlib.pyplot as plt

from bluebrain_models.model_validations import visual_cortex

from pytest import mark
from analysis_neuro.io import save_result
from analysis_neuro.io import load_result
from analysis_neuro.testing import assert_results_equal


PREV_RESULTS_PATH = Path(__file__).parent / "previous_results"


def compare_results(validation, model):
    new = validation(model)
    prevpath = PREV_RESULTS_PATH / model.label / validation.__name__
    print("PREVPATH_ESITS", prevpath, prevpath.exists())
    if not (prevpath / 'prev_result').exists():
        previous = {}
        prevpath.parent.mkdir(exist_ok=True)
        prevpath.mkdir(exist_ok=True)
    else:
        previous = load_result(prevpath / "prev_result")
    try:
        #import pandas as pd; old = pd.read_csv(previous['measurements'])
        assert_results_equal(new, previous)
    except AssertionError as ae:
        save_result(new, prevpath / "new_result")
        string = (
            f"\nCompare results in \n{prevpath.resolve()}/new_result\n"
            f"And\n{prevpath.resolve()}/prev_result\n\n."
            "If the new result is preferred, "
            f"move the new result to \n{prevpath.resolve()}/prev_result\n"
        )
        raise AssertionError(str(ae) + string) from ae
    except TypeError as te:
        save_result(new, prevpath / "new_result")
        raise te

model_scopes = [
    (model, validation)
    for model in visual_cortex.models for validation in visual_cortex.validations]


@mark.parametrize('model,validation', model_scopes)
def test_model_validation(model, validation):
    plt.clf()
    compare_results(validation, model)
