from pathlib import Path
from bluebrain_models import BBPCircuit
from analysis_neuro.io import save_result


def validate_model(validations, model_path):
    model = BBPCircuit(model_path)
    validation_path = Path(model_path).parent.parent / 'validations'
    validation_path.mkdir(exist_ok=True)
    for v in validations:
        result = v(model)
        path = validation_path / v.__name__
        save_result(result, path)
