import bluepysnap as bp
import numpy as np
import pandas as pd
import pytest as pyt
from voxcell.nexus.voxelbrain import Atlas

from analysis_neuro import terms
from bluebrain_models import BBPCircuit


class TestOnaCircuit:
    @classmethod
    def setup_class(cls):
        cls.circuit_model = BBPCircuit(cls.circuit_path)
        cls.circuit = cls.circuit_model._circuit


class TestOnVISp(TestOnaCircuit):
    circuit_path = (
        "/gpfs/bbp.cscs.ch/project/proj148/scratch/V1/sonata/circuit_config.json"
    )

    def test_no_params_gets_all_cells(self):
        assert self.circuit_model.cell_count(pd.DataFrame()).values[0, 0] == len(
            self.circuit.nodes.ids()
        )

    def test_cell_counts_for_layer(self):
        to_retrieve = pd.DataFrame(
            {terms.LAYER: ["L1", "L2", "L3", "L23", "L4", "L5", "L6"]}
        )
        cell_counts = self.circuit_model.cell_count(to_retrieve)
        expectations = [
            len(self.circuit.nodes.ids({"layer": 1})),
            len(self.circuit.nodes.ids({"layer": 2})),
            len(self.circuit.nodes.ids({"layer": 3})),
            len(self.circuit.nodes.ids({"layer": [2, 3]})),
            len(self.circuit.nodes.ids({"layer": 4})),
            len(self.circuit.nodes.ids({"layer": 5})),
            len(self.circuit.nodes.ids({"layer": 6})),
        ]
        pd.testing.assert_frame_equal(
            cell_counts,
            pd.DataFrame(
                {
                    terms.LAYER: ["L1", "L2", "L3", "L23", "L4", "L5", "L6"],
                    terms.CELL_COUNT: expectations,
                }
            ),
        )

    def test_cell_density(self):
        to_retrieve = pd.DataFrame(
            {terms.LAYER: ["L2", "L3", "L5"], terms.REGION: "VISp"}
        )
        cell_densities = self.circuit_model.cell_density(to_retrieve)
        expectations = np.array(
            [
                len(self.circuit.nodes.ids({"layer": 2})),
                len(self.circuit.nodes.ids({"layer": 3})),
                len(self.circuit.nodes.ids({"layer": 5})),
            ],
            dtype=np.float64,
        )
        atlas = Atlas.open(
            "/gpfs/bbp.cscs.ch/project/proj82/entities/atlas/ThalNCX/20210531/"
        )
        masks = [
            atlas.get_region_mask("VISp2"),
            atlas.get_region_mask("VISp3"),
            atlas.get_region_mask("VISp5"),
        ]
        for i, m in enumerate(masks):
            new = m.raw.copy()
            new[..., : int(new.shape[2] / 2)] = 0
            masks[i] = m.with_data(new)
        print([mask.raw.sum() for mask in masks])
        vols = np.array(
            [mask.raw.sum() * mask.voxel_volume * 1e-9 for mask in masks]
        )  # um3 to mm3
        print(expectations)
        print(vols)
        expectations /= vols
        pd.testing.assert_frame_equal(
            cell_densities,
            pd.DataFrame(
                {
                    terms.LAYER: ["L2", "L3", "L5"],
                    terms.REGION: "VISp",
                    terms.CELL_DENSITY: expectations,
                }
            ),
        )

    def test_unknown_param(self):
        """
        When an unknown parameter is provided to a cell-based query for the
        model, it should warn that it is ignoring it, and then proceed.

        The warning should clarify what the decision to ignore represents
        scientifically:
           namely that all the cells in the model satisfy the parameter
        """
        matchstr = (
            r"unknown parameter.*\nAssumption: all cells in the model"
            r" satisfy the requirement a nonsensical parameter: 0"
        )
        with pyt.warns(match=matchstr) as w:
            cell_count = self.circuit_model.cell_count(
                pd.DataFrame({"a nonsensical parameter": [0]})
            )
        assert cell_count[terms.CELL_COUNT][0] == len(self.circuit.nodes.ids())


class TestonThal(TestOnaCircuit):

    circuit_path = "/gpfs/bbp.cscs.ch/project/proj82/circuits/Thalamus/20220125/sonata/circuit_config.json"

    def test_cell_counts_for_region_with_subregions(self):
        to_retrieve = pd.DataFrame(
            {terms.REGION: ["RT", "LGd", "TH", "SSp-ll"]}
        )  # also check empty region
        cell_counts = self.circuit_model.cell_count(to_retrieve)
        expectation = [
            len(self.circuit.nodes.ids({"region": "RT"})),
            len(
                self.circuit.nodes.ids(
                    {"region": ["LGd", "LGd-sh", "LGd-co", "LGd-ip"]}
                )
            ),
            len(self.circuit.nodes.ids()),
            0,
        ]
        pd.testing.assert_frame_equal(
            cell_counts, to_retrieve.assign(**{terms.CELL_COUNT: expectation})
        )


# TODO: testonhippocampus
# TODO: test combination of regions or layers?
# TODO: invalid parameter
