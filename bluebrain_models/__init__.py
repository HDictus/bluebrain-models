from pathlib import Path
import bluepysnap as bp
import analysis_neuro as ana
from voxcell.nexus.voxelbrain import Atlas


class BBPCircuit:
    """
    A model representing (part of) a rodent brain.
    """
    
    def __init__(self, config_path, label='model'):
        self.circuit = bp.Circuit(config_path)
        self.label = label

    def cell_count(self, parameters):
        return self.cell_ids(parameters).groupby([c for c in parameters])[
            'gid'].nunique().reset_index()

    def cell_ids(self, parameters):
        data = []
        for i, row in parameters:
            if row[LAYER] == 'L23':
                layer = [2, 3]
            else:
                layer = int(row[LAYER][1])
        



class BBPAtlas:
    """
    A model representing the cellular composition of one or more rodent brains.
    """

    def __init__(self, atlas_path, label='atlas'):
        self._path = Path(atlas_path)
        self._atlas = Atlas.open(atlas_path)
        self.label = label

    
