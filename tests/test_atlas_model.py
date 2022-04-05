from bluebrain_models.atlas import AtlasModel
import numpy as np
from numpy import testing as npt
from analysis_library import terminology as terms
from voxcell.nexus.voxelbrain import Atlas
import pytest as pyt


# TODO: see prototype tests and write a series of them for the functionality
#   of region_volume


def mask_blank_parameters_is_whole_atlas(atlas_model, atlas):
    atlas = Atlas.open(atlas_model.path)
    npt.assert_array_equal(
        atlas_model.mask({}).raw, atlas.load_data('brain_regions').raw != 0)


class TestOnBBA2019:

    atlas_model = AtlasModel(
        "/gpfs/bbp.cscs.ch/project/proj68/entities/"
        "dev/atlas/ccf_2017-50um/20181114")

    atlas = Atlas.open(
        "/gpfs/bbp.cscs.ch/project/proj68/entities/"
        "dev/atlas/ccf_2017-50um/20181114")

    def test_mask_blank_params(self):
        mask_blank_parameters_is_whole_atlas(self.atlas_model, self.atlas)

    def test_region_mask(self):
        npt.assert_array_equal(
            self.atlas_model.mask({terms.REGION: 'SSp'}).raw,
            self.atlas.get_region_mask('SSp').raw)

    def test_mask_layer(self):
        npt.assert_array_equal(
            self.atlas_model.mask({terms.LAYER: 'L4'}).raw,
            self.atlas.get_region_mask("@.*4$").raw)

    def test_mask_multiple_regions_and_layers(self):
        npt.assert_array_equal(
            self.atlas_model.mask(
                {terms.REGION: ['SSp-ll', 'SSp-bfd'],
                 terms.LAYER: ['L1', 'L4', 'L5', 'L6']}).raw,
            np.logical_and(
                np.logical_or(
                    self.atlas.get_region_mask('SSp-ll').raw,
                    self.atlas.get_region_mask('SSp-bfd').raw),
                self.atlas.get_region_mask('@.*[1456][ab]?$').raw))

    def test_region_volume(self):
        paramsets = [
            {terms.REGION: 'SSp'},
            {terms.LAYER: 'L4'},
            {terms.REGION: ['SSp-ll', 'SSp-bfd'],
             terms.LAYER: ['L1', 'L4', 'L5', 'L6']}
        ]
        for params in paramsets:
            modeloutput = self.atlas_model.region_volume(params)
            expectation = (self.atlas_model.mask(params).raw.sum()
                           * self.atlas.load_data('brain_regions').voxel_volume
                           * 1e-9)  # convert to mm3
            print(modeloutput)
            print(expectation)
            assert np.allclose(modeloutput, expectation)

        return

    def test_cell_density_no_params(self):
        exp_dens = (self.atlas.load_data('[cell_density]EXC').raw
             + self.atlas.load_data('[cell_density]INH').raw)
        allregions = self.atlas.load_data("brain_regions").raw > 0
        assert self.atlas_model.cell_density({}) == exp_dens[allregions].mean()
        return

    def test_cell_density_spatial(self):
        params = {terms.REGION: ['SSp-ll', 'SSp-bfd'],
                  terms.LAYER: ['L1', 'L4', 'L5', 'L6']}
        assert self.atlas_model.cell_density(params) ==\
            (self.atlas.load_data('[cell_density]EXC').raw
             + self.atlas.load_data('[cell_density]INH').raw)[
                 self.atlas_model.mask(params).raw].mean()

    # TODO: there should be some kind of warning when a model
    #    ignores a parameter
    def test_cell_density_mtype(self):
        assert False


class TestOnO1:

    atlas_model = AtlasModel(
        "/gpfs/bbp.cscs.ch/project/proj66/entities/dev/atlas/O1-152/")
    atlas = Atlas.open(
        "/gpfs/bbp.cscs.ch/project/proj66/entities/dev/atlas/O1-152/")

    def test_mask_blank_params(self):
        mask_blank_parameters_is_whole_atlas(self.atlas_model, self.atlas)

    def test_warns_region(self):
        with pyt.warns(Warning):
            npt.assert_array_equal(
                self.atlas_model.mask({terms.REGION: 'SSp'}).raw,
                self.atlas.load_data("brain_regions").raw != 0)


# TODO: test cell density with no params on paxinoswatson for circuit
#   because the circuit has not populated the whole atlas
#   so it will have to establish its represented regions
class TestPaxinosWatson:

    atlas_model = AtlasModel(
        "/gpfs/bbp.cscs.ch/project/proj83/data/atlas/S1/MEAN/P14-MEAN/")
    atlas = Atlas.open(
        "/gpfs/bbp.cscs.ch/project/proj83/data/atlas/S1/MEAN/P14-MEAN/")

    def test_mask_blank_params(self):
        mask_blank_parameters_is_whole_atlas(self.atlas_model, self.atlas)

    def test_region_mask(self):
        npt.assert_array_equal(
            self.atlas_model.mask({terms.REGION: 'SSp'}).raw,
            self.atlas.get_region_mask("S1").raw)

    def test_mask_multiple_layers(self):
        npt.assert_array_equal(
            self.atlas_model.mask(
                {terms.LAYER: ['L1', 'L4']}).raw,
            np.logical_or(
                self.atlas.get_region_mask("@L1").raw,
                self.atlas.get_region_mask("@L4").raw))

    def test_warns_column(self):
        with pyt.warns(Warning):
            npt.assert_array_equal(
                self.atlas_model.mask({terms.COLUMN: 'mc2'}).raw,
                self.atlas.load_data("brain_regions").raw != 0)

    def test_mask_region_layer(self):
        npt.assert_array_equal(
            self.atlas_model.mask(
                {terms.REGION: "SSp-ll", terms.LAYER: ['L1', 'L4']}).raw,
            np.logical_and(
                self.atlas.get_region_mask("S1HL").raw,
                np.logical_or(
                    self.atlas.get_region_mask("@L1").raw,
                    self.atlas.get_region_mask("@L4").raw)))

    # def test_cell_density(self):
    #     npt.assert_array_equal(
    #         self.adapted.cell_density({"region": "SSp-m"}),
    #         np.nansum([
    #             self.atlas.load_data("[cell_density]{}".format(sc)).raw
    #             for sc in ("EXC", "INH")], axis=0)[
    #                     self.atlas.get_region_mask("S1J").raw])

    # def test_mtype_density(self):
    #     npt.assert_array_equal(
    #         self.adapted.cell_density({
    #             "mtype": "IPC",
    #             "region": "SS"}),
    #         np.nansum([self.atlas.load_data(
    #                        "[cell_density]L2_IPC").raw,
    #                    self.atlas.load_data(
    #                        "[cell_density]L6_IPC").raw],
    #                   axis=0)[
    #                       self.atlas.get_region_mask("SSCtx").raw])

def test_custom_mask_function():

    # TODO: improve like circuit: use params
    def newparamfilt(atlas, value):
        return atlas.load_data("brain_regions").raw == value

    atlas_model = AtlasModel(
        "/gpfs/bbp.cscs.ch/project/proj83/data/atlas/S1/MEAN/P14-MEAN/",
        mask_functions={'newparam': newparamfilt})
    atlas = atlas_model._atlas

    npt.assert_array_equal(
        atlas_model.mask({'newparam': 42}).raw,
        atlas.load_data("brain_regions").raw == 42)

# TODO: support column, mtype, sclass, morph subclass, depth, relative layer depth
