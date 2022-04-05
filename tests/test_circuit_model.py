import bluepy as bp
from pathlib import Path
from mock import patch
import pandas.testing as pdt
import numpy as np
from bluebrain_models.circuit import CircuitModel
from analysis_library import terminology as terms
import pytest as pyt
from tempfile import TemporaryDirectory


# TODO: implement caching for different regions
class TestOnNCX:

    circuit_path = "/gpfs/bbp.cscs.ch/project/proj82/scratch/circuits/small_test_circuit"
    circuit_model = CircuitModel(circuit_path)

    circuit = circuit_model._circuit


    def test_num_cells_no_params(self):
        assert self.circuit_model.num_cells({})\
            == self.circuit.cells.get().shape[0]

    def test_nonlist_param_listified(self):
        assert self.circuit_model.num_cells({terms.LAYER: "L2"}) == \
            len(self.circuit.cells.ids({bp.Cell.LAYER: 2}))

    def test_num_cells_regions_and_layers(self):
        assert self.circuit_model.num_cells(
            {terms.REGION: ['VISp', 'SSp-ll'],
             terms.LAYER: ['L2', 'L3']}) ==\
             len(self.circuit.cells.ids(
                 {bp.Cell.LAYER: [2, 3],
                  bp.Cell.REGION: ['VISp@left', 'VISp@right', 'SSp-ll@left', 'SSp-ll@right']}))

    def test_num_cells_additional_param(self):
        with pyt.warns(Warning):
            assert self.circuit_model.num_cells(
                {terms.REGION: ['VISp', 'SSp-ll'],
                 "unknown argument": 'value',
                 terms.LAYER: ['L2', 'L3']}) ==\
                 len(self.circuit.cells.ids(
                     {bp.Cell.LAYER: [2, 3],
                      bp.Cell.REGION: ['VISp@left', 'VISp@right', 'SSp-ll@left', 'SSp-ll@right']}))


# def test_cache_for_region():
#     with TemporaryDirectory() as temp_cache:
#         cmodel = CircuitModel("/gpfs/bbp.cscs.ch/project/proj82/scratch/circuits/small_test_circuit", cache=temp_cache)
#         cmodel.num_cells({terms.REGION: "VISp"})
#         assert (Path(temp_cache) / "VISp.csv").exists
#         import pandas as pd
#         fake_n_cells = 5
#         fake_cache = pd.DataFrame(
#             {terms.REGION: ['VISp'] * fake_n_cells})
#         fake_cache.to_csv(Path(temp_cache) / "VISp.csv")
#         with patch("pandas.read_csv") as mockread:
#             ncells = cmodel.num_cells({terms.REGION: "VISp"})
#             mockread.assert_called_with(Path(temp_cache) / "VISp.csv")
#             assert ncells == fake_n_cells


def test_custom_cell_filter():
    """the user should be able to provide a one-time filter to quickly use a model not yet officially supported."""
    cells = bp.Circuit("/gpfs/bbp.cscs.ch/project/proj82/scratch/circuits/small_test_circuit/CircuitConfig").cells.get()
    print(cells)
    cell_mask = np.array(np.random.randint(0, 1, size=cells.shape[0]), dtype=bool)
    print(cell_mask)
    print(cells[cell_mask])
    def wierd_layer_filter(model, cells, params):
        return cells[cell_mask]

    cmodel = CircuitModel("/gpfs/bbp.cscs.ch/project/proj82/scratch/circuits/small_test_circuit",
                          cell_filters={terms.LAYER: wierd_layer_filter})
    pdt.assert_frame_equal(cmodel._get_cells({terms.LAYER: 'whatever'}),
                           cells[cell_mask])


class TestOnO1:

    circuit_path = "/gpfs/bbp.cscs.ch/project/proj1/circuits/SomatosensoryCxS1-v5.r0/O1/merged_circuit/"
    circuit_model = CircuitModel(circuit_path)
    circuit = circuit_model._circuit

    def test_region_volume_cell_density_not_implemented(self):
        with pyt.raises(TypeError) as te:
            self.circuit_model.region_volume({})
        assert "no atlas for this circuit" in str(te)

    def test_warns_region(self):
        with pyt.warns(Warning):
            assert self.circuit_model.num_cells({terms.REGION: 'VISp'}) == len(self.circuit.cells.ids())
        return

    def test_gets_layers(self):
        assert self.circuit_model.num_cells({terms.LAYER: ['L2', 'L3']}) ==\
            len(self.circuit.cells.ids({bp.Cell.LAYER: [2, 3]}))

    def test_gets_mtypes(self):
        pdt.assert_frame_equal(
            self.circuit_model._get_cells({terms.MTYPE: 'L23_PC'}),
            self.circuit.cells.get({bp.Cell.MTYPE: 'L23_PC'}))

        pdt.assert_frame_equal(
            self.circuit_model._get_cells(
                {terms.MTYPE: ['L23_PC', 'L5_MC']}),
            self.circuit.cells.get({bp.Cell.MTYPE: ['L23_PC', 'L5_MC']}))


# TODO: test uses MORPHOLOGY_SUBCLASS
# TODO: test uses MORPH_CLASS
# TODO: test uses SYNAPSE_CLASS
# TODO: test uses mtypes
# TODO: test warns missing mtype
# TODO: test warns missing region
# TODO: test can use new mtype convention for old circuits
# TODO: test can use simplified conventions for new circuits (e.g. L23_PC, etc.)
#    specifically an ontology thing maybe?
# TODO: test can use mtypes with old convetion
