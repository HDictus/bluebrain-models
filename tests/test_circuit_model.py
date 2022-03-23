import bluepy as bp
from pathlib import Path
from mock import patch
from bluebrain_models.circuit import CircuitModel
from analysis_library import terminology as terms
from tempfile import TemporaryDirectory


# TODO: implement caching for different regions
class TestOnNCX:

    circuit_path = "/gpfs/bbp.cscs.ch/project/proj82/scratch/circuits/small_test_circuit"
    circuit_model = CircuitModel(circuit_path)

    circuit = circuit_model._circuit._circuit


    def test_num_cells_no_params(self):
        assert self.circuit_model.num_cells({})\
            == self.circuit.cells.get().shape[0]

    def test_num_cells_regions_and_layers(self):
        print(
            self.circuit.cells.get(
                 {bp.Cell.LAYER: [2, 3],
                  bp.Cell.REGION: ['VISp@left', 'VISp@right', 'SSp-ll@left', 'SSp-ll@right']}, properties=['region', 'layer']))
        assert self.circuit_model.num_cells(
            {terms.REGION: ['VISp', 'SSp-ll'],
             terms.LAYER: ['L2', 'L3']}) ==\
             len(self.circuit.cells.ids(
                 {bp.Cell.LAYER: [2, 3],
                  bp.Cell.REGION: ['VISp@left', 'VISp@right', 'SSp-ll@left', 'SSp-ll@right']}))


    def test_num_cells_additional_param(self):
        # TODO: should test that unused parameters are warned about
        assert False
        return


def test_cache_for_region():
    with TemporaryDirectory() as temp_cache:
        cmodel = CircuitModel("/gpfs/bbp.cscs.ch/project/proj82/scratch/circuits/small_test_circuit", cache=temp_cache)
        cmodel.num_cells({terms.REGION: "VISp"})
        assert (Path(temp_cache) / "VISp.csv").exists
        import pandas as pd
        fake_n_cells = 5
        fake_cache = pd.DataFrame(
            {terms.REGION: ['VISp'] * fake_n_cells})
        fake_cache.to_csv(Path(temp_cache) / "VISp.csv")
        with patch("pandas.read_csv") as mockread:
            ncells = cmodel.num_cells({terms.REGION: "VISp"})
            mockread.assert_called_with(Path(temp_cache) / "VISp.csv")
            assert ncells == fake_n_cells
