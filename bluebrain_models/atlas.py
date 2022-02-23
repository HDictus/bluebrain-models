from dataclasses import dataclass
from os import PathLike
from typing import Union
import numpy as np
from nptyping import NDArray, Bool
from voxcell.nexus.voxelbrain import Atlas
from analysis_library import terminology as terms


def _listify(maybe_a_list):
    if not isinstance(maybe_a_list, list):
        return [maybe_a_list]
    return maybe_a_list


# TODO: atlas should raise error if invalid url is provided at init


@dataclass
class AtlasModel:

    path: Union[PathLike, str]
    label: str = 'atlas'
    _voxcell_atlas = None

    @property
    def _atlas(self):
        """the Atlas instance used by the model"""
        if self._voxcell_atlas is None:
            self._voxcell_atlas = Atlas.open(
                self.path)
        return self._voxcell_atlas

    def mask(self, params: dict) -> NDArray[Bool]:
        """
        get a boolean mask of the parts of the brain represented by params
        """
        # for now we assume cortex, TODO: consider hippocampus
        total_mask = self._atlas.load_data('brain_regions').raw != 0

        layers = _listify(params.get(terms.LAYER, []))
        if layers:
            lnums = ''.join([l[1] for l in layers])
            print(lnums)
            layer_mask = self._atlas.get_region_mask(
                f"@.*[{lnums}][ab]?$").raw
            total_mask = np.logical_and(total_mask, layer_mask)

        regions = _listify(params.get(terms.REGION, []))
        if regions:
            print(regions)
            query = "|".join(regions)
            print(query)
            region_mask = self._atlas.get_region_mask(
                f"@{query}").raw
            total_mask = np.logical_and(total_mask, region_mask)
        return total_mask

    @property
    def voxel_volume(self):
        """the volume of a voxel in the atlas, in mm3"""
        return self._atlas.load_data('brain_regions').voxel_volume * 1e-9

    def region_volume(self, params: dict) -> float:
        """the volume of the part described by params in mm3"""
        return self.mask(params).sum() * self.voxel_volume

    def cell_density(self, params):
        # for now assume only spatial
        density = sum(
            self._atlas.load_data(f'[cell_density]{sclass}').raw
            for sclass in ('EXC', 'INH'))
        return density[self.mask(params)].mean()
