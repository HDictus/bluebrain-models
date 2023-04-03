from pathlib import Path
from bluebrain_models import BBPCircuit
from analysis_neuro.io import save_result

def validate_model(validations, model_path):
    model = BBPCircuit(model_path)
    validations = Path(model_path) / 'validations'
    validations.mkdir(exist_ok=True)
    for v in validations:
        result = v(model)
        path = validations / v.__name__
        save_result(result, path)
