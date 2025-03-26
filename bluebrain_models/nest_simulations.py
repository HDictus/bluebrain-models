
import pandas as pd
import numpy as np
from bluebrain_models.subset import create_subset, choose_subset_dir

class NestSimulations:
    
    def __init__(self, nest_dir):
        self.nest_dir = nest_dir
        return
    
    def create_subset(self, cell_ids, name, exclude_edgepops=None):
        # TODO: I get the impression this should be its own object or module
        cellids = pd.DataFrame(cell_ids, columns=['pop', 'ids'])
        return create_subset(self.nest_dir, cellids, name)
        
    def simulate(self, stimuli, subset=None):
        if subset is not None:
            circuit_dir = choose_subset_dir(self.nest_dir, subset)
            if not circuit_dir.exists():
                raise IOError(f"No subset named {subset} was created")
            self.launch_simulation(stimuli, circuit_dir=circuit_dir)
            return
        raise NotImplementedError()
    
    def launch_simulation(self, stimuli, circuit_dir):
        return