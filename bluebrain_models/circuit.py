from dataclasses import dataclass
from lazy import lazy
from os import PathLike
from pathlib import Path
from analysis_library import terminology as terms
import circuit_wrapper as cw

# TODO: models should warn when argument is not used
# TODO: circuit_wrapper should be part of this library. maybe?
# TODO: make model modular


def _cwterms(params):
    """
    convert the parameter names to the circuit wrapper terminology
    fortunately the values have the same format
    """
    # TODO: complete these
    # TODO: make circuit wrapper use analysis_library terminology/merge circuit wrapper
    # TODO: this should raise an error if not there or sth
    cwt = {
        terms.LAYER: cw.terms.LAYER,
        terms.REGION: cw.terms.REGION,
        'mtype': cw.terms.MTYPE}
    return {cwt[term]: value for term, value in params.items() if term in cwt}


@dataclass
class CircuitModel:

    circuit_path: PathLike
    label: str = 'in-silico'

    def __post_init__(self):
        self.circuit_path = Path(self.circuit_path)

    @lazy
    def _circuit(self):
        return cw.CircuitWrapper(Path(self.circuit_path) / "CircuitConfig")

    @lazy
    def atlas_model(self):
        from .atlas import AtlasModel
        return AtlasModel(self._circuit.atlas.dirpath)

    def num_cells(self, params):
        print("get cells")
        return len(self._circuit.cells.ids(_cwterms(params)))

    def region_volume(self, params):
        return self.atlas_model.region_volume(params)

    def cell_density(self, params):
        return self.num_cells(params) / self.region_volume(params)
