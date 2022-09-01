import analysis_neuro as ana
import bluepysnap as bp
import pandas as pd
from bluebrain_models import BBPCircuit


class TestOnVISp:

    circuit_path = "/gpfs/bbp.cscs.ch/project/proj148/scratch/V1/sonata/circuit_config.json"
    circuit = bp.Circuit(circuit_path)
    circuit_model = BBPCircuit(circuit_path)
    
    def test_cell_counts_for_layer(self):
        to_retrieve = pd.DataFrame({
            ana.LAYER: ['L1', 'L2', 'L3', 'L23', 'L4', 'L5', 'L6']})
        cell_counts = self.circuit_model.cell_count(to_retrieve)
        expectations = [
            len(self.nodes.ids({'layer': 1})),
            len(self.nodes.ids({'layer': 2})),
            len(self.nodes.ids({'layer': 3})),
            len(self.nodes.ids({'layer': [2, 3]})),
            len(self.nodes.ids({'layer': 4})),
            len(self.nodes.ids({'layer': 5})),
            len(self.nodes.ids({'layer': 6}))]
        pd.testing.assert_frame_equal(
            cell_counts,
            pd.DataFrame({
                ana.LAYER: ['L1', 'L2', 'L3', 'L23', 'L4', 'L5', 'L6'],
                ana.CELL_DENSITY: expectations}))
            
