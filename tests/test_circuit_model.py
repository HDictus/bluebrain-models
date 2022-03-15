import bluepy as bp
from bluebrain_models.circuit import CircuitModel
from analysis_library import terminology as terms


# TODO: implement caching for different regions
class TestOnNCX:

    circuit_model = CircuitModel("/gpfs/bbp.cscs.ch/project/proj68/circuits/Isocortex/20190307")

    circuit = circuit_model._circuit._circuit

    def test_num_cells_no_params(self):
        assert self.circuit_model.num_cells({})\
            == self.circuit.cells.get().shape[0]

    def test_num_cells_regions_and_layers(self):
        print(len(self.circuit.cells.ids({ bp.Cell.LAYER: [2, 3], bp.Cell.REGION: ['VISp@left', 'VISp@right', 'SSp-ll@left', 'SSp-ll@right']})))
        assert self.circuit_model.num_cells(
            {terms.REGION: ['VISp', 'SSp-ll'],
             terms.LAYER: ['L2', 'L3']}) ==\
             len(self.circuit.cells.ids(
                 {bp.Cell.LAYER: [2, 3],
                  bp.Cell.REGION: ['VISp@left', 'VISp@right' 'SSp-ll@left', 'SSp-ll@right']}))


    def test_num_cells_additional_param(self):

        return
