import warnings
from dataclasses import dataclass
from os import PathLike
from lazy import lazy
from typing import Union
import numpy as np
from nptyping import NDArray, Bool
from voxcell.nexus.voxelbrain import Atlas
from analysis_library import terminology as terms


def _listify(maybe_a_list):
    if isinstance(maybe_a_list, tuple):
        return list(maybe_a_list)
    if not isinstance(maybe_a_list, list):
        return [maybe_a_list]
    return maybe_a_list


# TODO: atlas should raise error if invalid url is provided at init

# class _RegionMask:

#     def __init__(self, atlas):



# class _AtlasMasks:
#     """helper class for AtlasAdapter,
#     handles getting the mask for a parameters"""

#     def __init__(self, atlas, represented_region=None):
#         self._atlas = atlas
#         self._layer_mask = _LayerMask(atlas)
#         self._region_mask = _RegionMask(atlas)
#         self._column_mask = _ColumnMask(atlas)
#         self.represented_region = represented_region

#     def get(self, parameters):
#         """get the mask for parameters"""
#         masks = [self._atlas.load_data("brain_regions").raw > 0]

#         if REGION in parameters:
#             region_mask = np.any(
#                 [self._region_mask.get(region)
#                  for region in _list_if_not_list(parameters[REGION])], axis=0)
#             masks.append(region_mask)

#         if LAYER in parameters:
#             layer_mask = np.any(
#                 [self._layer_mask.get(layer)
#                  for layer in _list_if_not_list(parameters[LAYER])], axis=0)
#             masks.append(layer_mask)

#         if COLUMN in parameters:
#             column_mask = np.any(
#                 [self._column_mask.get(column)
#                  for column in _list_if_not_list(parameters[COLUMN])], axis=0)
#             masks.append(column_mask)

#         if self.represented_region is not None:
#             masks.append(self.represented_region)

#         return np.all(masks, axis=0)

        # total_mask = self._atlas.load_data('brain_regions').raw != 0

        # layers = _listify(params.get(terms.LAYER, []))
        # if layers:
        #     lnums = ''.join([l[1] for l in layers])
        #     print(lnums)
        #     layer_mask = self._atlas.get_region_mask(
        #         f"@.*[{lnums}][ab]?$").raw
        #     total_mask = np.logical_and(total_mask, layer_mask)

        # regions = _listify(params.get(terms.REGION, []))
        # if regions:
        #     print(regions)
        #     query = "|".join(regions)
        #     print(query)
        #     region_mask = self._atlas.get_region_mask(
        #         f"@{query}").raw
        #     total_mask = np.logical_and(total_mask, region_mask)
        # return total_mask


# TODO: rightaway I find using inheritance here annoying
#  requires more use of memory, more searching. Is there a better way?
# I think I get what I always disliked about OOP and inheritance
# you're working with hidden parameters: while with imperative or functional
# all available variables are explicitly in the function
# so, implementing a _ParameterMask should be simpler
#  a method that takes the atlas and returns the next method
#  a method that takes the atlas and parameter values
# TODO: implement this more convenient style
#   can we apply the same principle to the circuit?
# TODO: this is really overcomplicated
class _ParameterMask():
    """base class for objects which create masks for a particular parameter"""

    def __init__(self, atlas):
        """initialize the corresponding atlas"""
        self._atlas = atlas

    @lazy
    def _get_mask(self):
        """
        Select and return the function appropriate to create a mask for this atlas.
        """
        raise NotImplementedError

    def __call__(self, atlas, parameter_values):
        """
        Return a mask for the given parameter values
        """
        return self._get_mask(atlas, _listify(parameter_values))


def is_O1_atlas(atlas):
    return len(atlas.load_region_map().find("O1 mosaic", "name")) > 0


def is_paxinos_watson(atlas):
    """
    checks if region acronyms corresponding to paxinos-watson based
    somatosensory atlas are present. returns True if they are
    """
    rmap = atlas.load_region_map()
    if rmap.find("SSCtx", "acronym") or rmap.find("S1HL", 'acronym'):
        return True
    return False


def ABI_to_Paxinos(ABI_region):
    return ABI_region.replace("SSp", "S1").replace("-bfd", "BF")\
                     .replace("-ul", "FL").replace("-ll", "HL")\
                     .replace("-m", "J").replace("-tr", "Tr")\
                     .replace("-dz", "DZ").replace("-dzo", "DZO")\
                     .replace("-sh", "Sh").replace("-ulp", "ULp")\
                     .replace("SSs", "S2").replace("SS", "SSCtx")


# TODO: it seems like we just need a list of functions and conditions
#   one by one go through the conditions and use the function if they're satisfied
class _RegionMask(_ParameterMask):
    """Used to get a mask corresponding to particular region(s)"""

    def query_regions(self, atlas, regions):
        """simply query using given acronyms"""
        query = "|".join(regions)
        region_mask = self._atlas.get_region_mask(
            f"@{query}").raw
        print(query)
        return region_mask

    def give_warning(self, atlas, regions):
        """The atlas does not represent any particular region, ignore parameter"""
        warnings.warn(
            "region is not defined for an O1 circuit, ignoring parameter")
        return True

    def query_paxinos_watson(self, atlas, regions):
        """The atlas uses paxinos-watson region names. Translate to ABI"""
        return self.query_regions(
            atlas, [ABI_to_Paxinos(region) for region in regions])

    @lazy
    def _get_mask(self):
        # TODO: create AtlasProperties for efficiency's sake later
        if is_O1_atlas(self._atlas):
            return self.give_warning
        if is_paxinos_watson(self._atlas):
            return self.query_paxinos_watson
        return self.query_regions


def has_full_layers(atlas):
    return (atlas.load_region_map().find('@^L1$|.*;L1$', 'acronym')
            or atlas.load_region_map().find("@^SP$|.*;SP$", 'acronym'))


class _LayerMask(_ParameterMask):

    def query_layers(self, atlas, layers):
        """the layers are represented by a single digit. query with regex"""
        lnums = ''.join([l[1] for l in layers])
        layer_mask = self._atlas.get_region_mask(
            f"@.*[{lnums}][ab]?$").raw
        return layer_mask

    def whole_layers(self, atlas, layers):
        """the layers in the atlas are of the form L1, L2, SP, etc."""
        mask = np.any(
            [self._atlas.get_region_mask(f"@{layer}").raw
             for layer in layers],
            axis=0)
        return mask

    @lazy
    def _get_mask(self):
        if has_full_layers(self._atlas):
            return self.whole_layers
        return self.query_layers


class _Masks:
    """handles the retrieval of masks from an atlas"""

    _mapper = {
        terms.REGION: _RegionMask,
        terms.LAYER: _LayerMask}

    def __init__(self, atlas, mask_functions=None):
        if mask_functions is None:
            mask_functions = {}
        self._atlas = atlas

        self._maskfunctions = {
            param: mask_functions.get(param, False)
            or self._mapper[param](atlas)
            for param in list(self._mapper) + list(mask_functions)}

        return

    def __call__(self, params):
        mask = self._atlas.load_data("brain_regions").raw != 0
        for key, value in params.items():
            print(key, list(self._maskfunctions.keys()))
            if key in self._maskfunctions:
                parammask = self._maskfunctions[key](self._atlas, value)
                mask = np.logical_and(mask, parammask)
        return mask


@dataclass
class AtlasModel:

    path: Union[PathLike, str]
    label: str = 'atlas'
    _voxcell_atlas = None

    mask_functions: dict = None

    def __post_init__(self):
        self._masks = _Masks(self._atlas, mask_functions=self.mask_functions)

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

        return self._atlas.load_data('brain_regions').with_data(
            self._masks(params))


    @property
    def voxel_volume(self):
        """the volume of a voxel in the atlas, in mm3"""
        return self._atlas.load_data('brain_regions').voxel_volume * 1e-9

    def region_volume(self, params: dict) -> float:
        """the volume of the part described by params in mm3"""
        msk = self.mask(params)
        return msk.raw.sum() * self.voxel_volume

    def cell_density(self, params):
        # for now assume only spatial
        density = sum(
            self._atlas.load_data(f'[cell_density]{sclass}').raw
            for sclass in ('EXC', 'INH'))
        return density[self.mask(params).raw].mean()
