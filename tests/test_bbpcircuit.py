from analysis_neuro import terms
import bluepysnap as bp
import pandas as pd
from bluebrain_models import BBPCircuit


class TestOnVISp:
    # TODO: test nonsense layer
    circuit_path = "/gpfs/bbp.cscs.ch/project/proj148/scratch/V1/sonata/circuit_config.json"
    circuit = bp.Circuit(circuit_path)
    circuit_model = BBPCircuit(circuit_path)

    def test_no_params_gets_all_cells(self):
        assert self.circuit_model.cell_count(pd.DataFrame()).values[0, 0] ==\
            len(self.circuit.nodes.ids())
    
    def test_cell_counts_for_layer(self):
        to_retrieve = pd.DataFrame({
            terms.LAYER: ['L1', 'L2', 'L3', 'L23', 'L4', 'L5', 'L6']})
        cell_counts = self.circuit_model.cell_count(to_retrieve)
        expectations = [
            len(self.circuit.nodes.ids({'layer': 1})),
            len(self.circuit.nodes.ids({'layer': 2})),
            len(self.circuit.nodes.ids({'layer': 3})),
            len(self.circuit.nodes.ids({'layer': [2, 3]})),
            len(self.circuit.nodes.ids({'layer': 4})),
            len(self.circuit.nodes.ids({'layer': 5})),
            len(self.circuit.nodes.ids({'layer': 6}))]
        pd.testing.assert_frame_equal(
            cell_counts,
            pd.DataFrame({
                terms.LAYER: ['L1', 'L2', 'L3', 'L23', 'L4', 'L5', 'L6'],
                terms.CELL_COUNT: expectations}))
    


class TestonThal:

    circuit_path = "/gpfs/bbp.cscs.ch/project/proj82/circuits/Thalamus/20220125/sonata/circuit_config.json"
    circuit = bp.Circuit(circuit_path)
    circuit_model = BBPCircuit(circuit_path)

    def test_cell_counts_for_region_with_subregions(self):
        to_retrieve = pd.DataFrame({
            terms.REGION: ['RT', 'LGd', 'TH', 'SSp-ll']}) # also check empty region
        cell_counts = self.circuit_model.cell_count(to_retrieve)
        expectation = [
            len(self.circuit.nodes.ids({'region': 'RT'})),
            len(self.circuit.nodes.ids({'region': ['LGd', 'LGd-sh', 'LGd-co', 'LGd-ip']})),
            len(self.circuit.nodes.ids()),
            0]
        pd.testing.assert_frame_equal(
            cell_counts,
            to_retrieve.assign(**{terms.CELL_COUNT: expectation}))


# TODO: testonhippocampus
# TODO: test case where a cell count is zero
# TODO: test combination of regions or layers?
