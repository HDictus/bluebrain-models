import numpy as np
import pandas as pd
import pytest as pyt
from voxcell.nexus.voxelbrain import Atlas

from analysis_neuro import terms
from bluebrain_models import BBPAtlas


class TestOnNCX:

    atlas_path = (
        "/gpfs/bbp.cscs.ch/project/proj68/entities/" "dev/atlas/ccf_2017-50um/20181114"
    )
    atlas = Atlas.open(atlas_path)
    atlas_model = BBPAtlas(atlas_path)

    def test_mask_blank_parameters(self):
        assert np.all(
            self.atlas_model._mask({}).raw
            == (self.atlas.load_data("brain_regions").raw > 0)
        )

    def test_mask_for_cortex_layer(self):

        assert np.all(
            self.atlas_model._mask({terms.LAYER: "L1"}).raw
            == self.atlas.get_region_mask("@.*1$").raw
        )
        assert np.all(
            self.atlas_model._mask({terms.LAYER: "L23"}).raw
            == self.atlas.get_region_mask("@.*[23]$").raw
        )
        assert np.all(
            self.atlas_model._mask({terms.LAYER: "L6"}).raw
            == self.atlas.get_region_mask("@.*6[ab]?$").raw
        )
        assert np.all(
            self.atlas_model._mask({terms.LAYER: "L6a"}).raw
            == self.atlas.get_region_mask("@.*6a$").raw
        )

    def test_mask_for_hippocampus_layer(self):
        assert np.all(
            self.atlas_model._mask({terms.LAYER: "SP"}).raw
            == np.logical_and(
                self.atlas.get_region_mask("@.*sp$").raw,
                self.atlas.get_region_mask("HIP").raw,
            )
        )
        assert np.all(
            self.atlas_model._mask({terms.LAYER: "SO"}).raw
            == np.logical_and(
                self.atlas.get_region_mask("@.*so$").raw,
                self.atlas.get_region_mask("HIP").raw,
            )
        )

        assert np.all(
            self.atlas_model._mask({terms.LAYER: "SLM"}).raw
            == np.logical_and(
                self.atlas.get_region_mask("@.*slm$").raw,
                self.atlas.get_region_mask("HIP").raw,
            )
        )

        assert np.all(
            self.atlas_model._mask({terms.LAYER: "SR"}).raw
            == np.logical_and(
                self.atlas.get_region_mask("@.*sr$").raw,
                self.atlas.get_region_mask("HIP").raw,
            )
        )

    def test_invalid_layers(self):
        # TODO: should we perhaps move to support these, e.g. through aliasing?
        with pyt.raises(AssertionError):
            self.atlas_model._mask({terms.LAYER: 1})
        with pyt.raises(AssertionError):
            self.atlas_model._mask({terms.LAYER: "II"})

    def test_mask_for_region(self):
        assert np.all(
            self.atlas_model._mask({terms.REGION: "VISp"}).raw
            == self.atlas.get_region_mask("VISp").raw
        )
        assert np.all(
            self.atlas_model._mask({terms.REGION: "TH"}).raw
            == self.atlas.get_region_mask("TH").raw
        )

    def test_mask_region_layer(self):
        assert np.all(
            self.atlas_model._mask({terms.REGION: "VISp", terms.LAYER: "L1"}).raw
            == self.atlas.get_region_mask("VISp1").raw
        )

    def test_mask_hemisphere(self):
        mask = self.atlas_model._mask({terms.REGION: "VISp", terms.HEMISPHERE: "left"})
        assert np.all(mask.raw[..., : int(mask.shape[2] / 2) + 1] == 0)
        assert np.all(
            mask.raw[..., int(mask.shape[2] / 2) + 1 :]
            == self.atlas.get_region_mask("VISp").raw[..., int(mask.shape[2] / 2) + 1 :]
        )

    def test_cell_density_region_layer(self):
        atlas = self.atlas
        tot = (
            atlas.load_data("[cell_density]EXC").raw
            + atlas.load_data("[cell_density]INH").raw
        )
        expected = pd.DataFrame(
            {
                terms.LAYER: ["L1", "L23", "SP"],
                terms.REGION: ["SSp-ll", "SSp", "CA1"],
                terms.CELL_DENSITY: [
                    tot[atlas.get_region_mask("SSp-ll1").raw].mean(),
                    tot[atlas.get_region_mask("@SSp.*[23]$").raw].mean(),
                    tot[atlas.get_region_mask("CA1sp").raw].mean(),
                ],
            }
        )
        pd.testing.assert_frame_equal(
            self.atlas_model.cell_density(expected[[terms.LAYER, terms.REGION]]),
            expected,
        )

    def test_region_volume(self):
        atlas = self.atlas
        voxvol = atlas.load_data("brain_regions").voxel_volume * 1e-9
        expected = pd.DataFrame(
            {
                terms.LAYER: ["L1", "L23", "SP"],
                terms.REGION: ["SSp-ll", "SSp", "CA1"],
                terms.REGION_VOLUME: [
                    atlas.get_region_mask("SSp-ll1").raw.sum() * voxvol,
                    atlas.get_region_mask("@SSp.*[23]$").raw.sum() * voxvol,
                    atlas.get_region_mask("CA1sp").raw.sum() * voxvol,
                ],
            }
        )
        pd.testing.assert_frame_equal(
            self.atlas_model.region_volume(expected[[terms.LAYER, terms.REGION]]),
            expected,
        )

        return
