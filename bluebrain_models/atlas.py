"""Methods for volumetric atlas models."""
from pathlib import Path

import numpy as np
import pandas as pd
import quaternion
from lazy import lazy
from voxcell.nexus.voxelbrain import Atlas

from analysis_neuro import terms


class BBPAtlas:
    """A model representing compositional and geometric brain data.

    Currently only supports CCFV3 allen institute mouse atlas.
    """

    def __init__(self, atlas_path, label="atlas"):
        """Initialize from a path to the atlas directory."""
        self._path = Path(atlas_path)
        self._atlas = Atlas.open(str(atlas_path))
        self.label = label
        self._mask_functions = {
            terms.LAYER: self._layer_mask,
            terms.REGION: self._region_mask,
            terms.HEMISPHERE: self._hemisphere_mask,
        }

    @lazy
    def _voxel_volume_mm3(self):
        return self._atlas.load_data("brain_regions").voxel_volume * 1e-9

    def _mask(self, parameters: dict):
        """Return a mask for parameters.

        Returns:
          N,J,K boolean numpy array representing the region described by
          parameters
        """
        voxeldata = self._atlas.load_data("brain_regions")
        masks = [voxeldata.raw != 0]
        for param in parameters:
            if param in self._mask_functions:
                masks.append(self._mask_functions[param](parameters))
        return voxeldata.with_data(np.all(masks, axis=0))

    def cell_density(self, parameters: pd.DataFrame):
        """Measure the density of cells in mm/um^3."""
        densities = self._densities(parameters)
        masks = self._masks(parameters)
        return parameters.assign(
            **{terms.CELL_DENSITY: [d[m].mean() for d, m in zip(densities, masks)]}
        )

    def _masks(self, parameters):
        for _, row in parameters.iterrows():
            yield self._mask({**row}).raw

    def _densities(self, parameters):
        if (self._path / "neuron_density_v3.nrrd").exists():
            total = self._atlas.load_data("neuron_density_v3").raw
        else:
            total = sum(
                self._atlas.load_data(f"[cell_density]{sclass}").raw for sclass in ("EXC", "INH")
            )
        return [total for _ in range(parameters.shape[0])]

    def cell_count(self, parameters):
        """Return the total number of cells described by parameters."""
        densities = self._densities(parameters)
        masks = self._masks(parameters)
        counts = [d[m].mean() * m.sum() * self._voxel_volume_mm3 for d, m in zip(densities, masks)]
        return parameters.assign(**{terms.CELL_COUNT: counts})

    def region_volume(self, parameters):
        """Return the volume occupied by the region described by parameters."""
        masks = list(self._masks(parameters))
        volumes = [m.sum() * self._voxel_volume_mm3 for m in masks]
        return parameters.assign(**{terms.REGION_VOLUME: volumes})

    def _layer_mask(self, parameters):
        layer = parameters[terms.LAYER]
        assert isinstance(layer, str), f"unknown layer format {layer}"
        if layer.startswith("L"):
            return self._isocortex_layer(layer)
        return self._hippocampus_layer(layer)

    def _hippocampus_layer(self, layer):
        assert layer in ("SP", "SO", "SR", "SLM"), f"unrecognized layer: {layer}"
        hippocampus = self._atlas.get_region_mask("HIP").raw
        return np.logical_and(self._atlas.get_region_mask(f"@.*{layer.lower()}$").raw, hippocampus)

    def _isocortex_layer(self, layer):
        if layer == "L23":
            return self._atlas.get_region_mask("@.*[23]$").raw
        if layer.endswith("a") or layer.endswith("b"):
            return self._atlas.get_region_mask(f"@.*{layer[1:]}$").raw
        assert layer[1:] in "123456", f"unknown layer format {layer}"
        return self._atlas.get_region_mask(f"@.*{layer[1:]}[ab]?$").raw

    def _region_mask(self, parameters):
        return self._atlas.get_region_mask(parameters[terms.REGION]).raw

    def _hemisphere_mask(self, parameters):
        brain_regions = self._atlas.load_data("brain_regions")
        halfway = int(np.ceil(brain_regions.shape[2] / 2))
        out = brain_regions.raw > 0
        if parameters[terms.HEMISPHERE] == "left":
            out[:, :, :halfway] = 0
            return out
        out[:, :, halfway:] = 0
        return out

    def _subregion_acronyms(self, acronym):
        """Get all the acronyms which are subregions of acronym."""
        atlas = self._atlas
        rmap = atlas.load_region_map()
        ids = rmap.find(acronym, "acronym", with_descendants=True)
        return [rmap.get(id_, "acronym") for id_ in ids]

    def _direction_vectors(self):
        """Get VoxelData of all direction vectors."""
        if (self._path / "direction-vectors.nrrd").exists():
            return self._atlas.load_data("direction-vectors")
        ori = self._atlas.load_data("orientation")
        copy = ori.raw.copy()
        if ori.raw.dtype == np.int8:
            copy = copy / 255
            invalid_ori = (copy == 0).all(axis=-1)
            copy[invalid_ori] = np.nan
        direction_vectors = quaternion.rotate_vectors(quaternion.from_float_array(copy), [0, 1, 0])
        vdata = ori.with_data(direction_vectors)
        vdata.save_nrrd(str(self._path / "direction-vectors.nrrd"))
        return vdata
