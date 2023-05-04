"""Tools for running validations."""
from pathlib import Path
from bluebrain_models import BBPCircuit
from analysis_neuro.io import save_result


def validate_model(validations, model_path):
    """
    Run a validation for the model with circuit config at model_path.

    saves a validation report in the base directory of the circuit,
    under 'validations'.
    """
    model = BBPCircuit(model_path)
    validation_path = Path(model_path).parent.parent / 'validations'
    validation_path.mkdir(exist_ok=True)
    for v in validations:
        result = v(model)
        path = validation_path / v.__name__
        save_result(result, path)
