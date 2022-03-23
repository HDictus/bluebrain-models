from dataclasses import dataclass
from lazy import lazy
from os import PathLike
from pathlib import Path
from analysis_library import terminology as terms
import circuit_wrapper as cw
import numpy as np
import pandas as pd


# TODO: models should warn when argument is not used
# TODO: circuit_wrapper should be part of this library. maybe?
# TODO: make model modular
# TODO: model should include metadata, which can be specified or loaded from nexus
#   includes name, species, age... (what else?)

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
    cache: PathLike = None

    def __post_init__(self):
        self.circuit_path = Path(self.circuit_path)
        if self.cache is not None:
            self.cache = Path(self.cache)

    @lazy
    def _circuit(self):
        return cw.CircuitWrapper(Path(self.circuit_path) / "CircuitConfig")

    @lazy
    def atlas_model(self):
        from .atlas import AtlasModel
        return AtlasModel(self._circuit.atlas.dirpath)

    def _get_cells(self, params):
        # TODO: really this should be up to some caching object to determine
        #   should just be incorporated into the cell filtering
        if self.cache and terms.REGION in params:
            celldf = self._check_cache(region=params[terms.REGION])
        else:
            celldf = self._circuit._circuit.cells.get()
        return self._filter_cells(celldf, params)

    def _check_cache(self, region):
        path = (self.cache / f"{region}.csv")
        if path.exists():
            return pd.read_csv(path)
        cells = self._filter_cells(self._circuit._circuit.cells.get(),
                                   {terms.REGION: region})
        cells.to_csv(path)
        return cells

    def _filter_cells(self, celldf, params):
        # TODO: fix translator, move it here, make it use cache
        # TODO: make circuit translation user-composable
        translated = self._circuit._translator(_cwterms(params))
        print(translated)
        for param, value in translated.items():
            celldf = celldf[np.isin(celldf[param], value)]
        print(celldf[['region', 'layer']])
        return celldf

    def num_cells(self, params):
        cells = self._get_cells(params)
        print(cells.index)
        return len(cells.index)

    def region_volume(self, params):
        return self.atlas_model.region_volume(params)

    def cell_density(self, params):
        return self.num_cells(params) / self.region_volume(params)



# # TODO: review this, it is overcomplicated
# class Cache:

#     def __init__(self, directory):
#         self.directory = Path(directory)
#         if not self.directory.exists():
#             self.directory.mkdir()
#         return

#     def check(region=None, target=None):
#         if isinstance(region, (list, tuple)):
#             return pd.concat([self.check(region=r)
#                               for r in region])

#         if region is None and target is None:
#             return None
#         if (self.directory / f"{region}.csv").exists():
#             return pd.read_csv(
