from dataclasses import dataclass
from lazy import lazy
from os import PathLike
import circuit_wrapper as cw


@dataclass
class CircuitModel:

    circuit_path: PathLike

    @lazy
    def _circuit(self):
        return cw.CircuitWrapper(self.circuit_path)

    @lazy
    def atlas_model(self):
        from .atlas import AtlasModel
        return AtlasModel(self._circuit.atlas.dirpath)

    def num_cells(self, params):
        return

    def region_volume(self, params):
        return self.atlas_model.region_volume(params)
