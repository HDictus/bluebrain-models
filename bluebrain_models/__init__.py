from pathlib import Path
import bluepysnap as bp
import pandas as pd
import numpy as np
from lazy import lazy
from analysis_neuro import terms
from voxcell.nexus.voxelbrain import Atlas


class BBPCircuit:
    """
    A model representing (part of) a rodent brain.
    """
    
    def __init__(self, config_path, label='model'):
        self.circuit = bp.Circuit(config_path)
        self.label = label

    @lazy
    def atlas(self):
        """
        atlas access via the bluepysnap circuit is coming.
        until then, assume we can use the latest ccfv3 atlas for geometric data
        """
        return BBPAtlas("/gpfs/bbp.cscs.ch/project/proj82/entities/atlas/ThalNCX/20210531/")
        
    def cell_count(self, parameters):
        if parameters is None or len(parameters.columns) == 0:
            ids = self.cell_ids(None)
            print(ids)
            return pd.DataFrame({terms.CELL_COUNT: ids.shape[0]},
                                index=[0])
        cell_count = self.cell_ids(parameters).groupby([c for c in parameters])[
            'gid'].nunique()
        # because we should preserve the order of parameters
        if len(parameters.columns) > 1:
            index = tuple(parameters.values)
        else:
            index = parameters.values[:, 0]
        print(cell_count, index)
        out = parameters.copy()
        out[terms.CELL_COUNT] = np.int64(cell_count[index])
        return out

    def cell_ids(self, parameters):
        if parameters is None or len(parameters.columns) == 0:
            ids = self.circuit.nodes.ids()
            return pd.DataFrame({'gid': ids})
        data = []
        for i, row in parameters.iterrows():
            if row[terms.LAYER] == 'L23':
                layer = [2, 3]
            else:
                layer = int(row[terms.LAYER][1])
            data.append(
                pd.DataFrame(dict(gid=self.circuit.nodes.ids({'layer': layer}), **row)))
        return pd.concat(data).reset_index(drop=True)
    

    def cell_density(self, parameters):
        volume = self.atlas.region_volume(parameters)
        cell_count = self.cell_count(parameters)
        return parameters.assign(
            **{terms.CELL_DENSITY: cell_count[terms.CELL_COUNT] / volume[terms.REGION_VOLUME]})
               
        

def _layer_mask(atlas, parameters):
    layer = parameters[terms.LAYER]
    assert isinstance(layer, str), f"unknown layer format {layer}"
    if layer.startswith("L"):
        return _isocortex_layer(atlas, layer)
    return _hippocampus_layer(atlas, layer)

def _hippocampus_layer(atlas, layer):
    assert layer in ('SP', 'SO', 'SR', 'SLM'), f"unrecognized layer: {layer}"
    hippocampus = atlas.get_region_mask("HIP").raw
    return np.logical_and(
        atlas.get_region_mask(f"@.*{layer.lower()}$").raw,
        hippocampus)

# TODO: presubiculum also has numerical layers
#  maybe we should raise an error if a region is not provided alongside the layer?
def _isocortex_layer(atlas, layer):
    if layer == 'L23':
        return atlas.get_region_mask("@.*[23]$").raw
    if layer.endswith('a') or layer.endswith('b'):
        return atlas.get_region_mask(f"@.*{layer[1:]}$").raw
    assert layer[1:] in '123456', f"unknown layer format {layer}" 
    return atlas.get_region_mask(f"@.*{layer[1:]}[ab]?$").raw


def _region_mask(atlas, parameters):
    return atlas.get_region_mask(parameters[terms.REGION]).raw


class BBPAtlas:
    """
    A model representing the cellular composition and geometry of 
    one or more rodent brains.

    Currently only supports CCFV3 allen institute mouse atlas.
    """

    def __init__(self, atlas_path, label='atlas'):
        self._path = Path(atlas_path)
        self._atlas = Atlas.open(atlas_path)
        self.label = label
        self._mask_functions = {
            terms.LAYER: _layer_mask,
            terms.REGION: _region_mask}
        
    def mask(self, parameters):
        vd = self._atlas.load_data("brain_regions")
        mask = vd.raw > 0
        for param in parameters:
            if param in self._mask_functions:
                mask = np.logical_and(
                    mask, self._mask_functions[param](self._atlas, parameters))
        return vd.with_data(mask)
            
    def cell_density(self, parameters):
        """
        Measure the density of cells in mm/um^3.

        Currently only supports total neuron density.
        e.g. sclass and mtype density is work in progress
        """
        total = sum(
            self._atlas.load_data(f'[cell_density]{sclass}').raw
            for sclass in ('EXC', 'INH'))
        densities = [
            total[self.mask(dict(**row)).raw].mean()
            for _, row in parameters.iterrows()]
            
        return parameters.assign(**{terms.CELL_DENSITY: densities})

    def cell_count(self, parameters):
        return parameters.assign(
            **{terms.CELL_COUNT:
               self.cell_density(parameters)[terms.CELL_DENSITY] *
               self.region_volume(parameters)[terms.REGION_VOLUME]})


    def region_volume(self, parameters):
        vol = self._atlas.load_data("brain_regions").voxel_volume * 1e-9
        volumes = [self.mask(dict(**row)).raw.sum() * vol
                   for _, row in parameters.iterrows()]
        return parameters.assign(**{
            terms.REGION_VOLUME: volumes})
