from bluebrain_models.model_validations import visual_cortex
from bluebrain_models import BBPCircuit
from analysis_neuro import io
from minicli import command
from pathlib import Path
import matplotlib.pyplot as plt


def validate(model_path: Path):
    model = BBPCircuit(model_path, simulator='NEST')
    validations_dir = model_path.parent / 'validations'
    validations_dir.mkdir(exist_ok=True)
    for validation in visual_cortex.validations:
        print(validation.__name__, '...')
        io.save_result(
            validation(model),
            validations_dir / validation.__name__
        )
        print('complete')
        # TODO: fix in analysis-neuro
        plt.close('all')

command(validate)