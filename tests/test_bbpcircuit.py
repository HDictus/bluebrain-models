from itertools import chain

import bluepysnap as bp
import numpy as np
import pandas as pd
import pytest as pyt
from blueetl.analysis import MultiAnalyzer
from mock import MagicMock
from voxcell.nexus.voxelbrain import Atlas
from pathlib import Path

from tempfile import TemporaryDirectory
from copy import deepcopy
import json
import shutil
from analysis_neuro import terms
from bluebrain_models import BBPCircuit
from mock import MagicMock
from voxcell.nexus.voxelbrain import Atlas


class TestOnaCircuit:

    stand_in_regions = None

    @classmethod
    def setup_class(cls):
        cls.circuit_model = BBPCircuit(cls.circuit_path, stand_in_regions=cls.stand_in_regions)
        cls.circuit = cls.circuit_model._circuit

    def temporary_circuit_model(self, tmp_path):
        """Create a circuit model that has analysis configs cached in tmp_dir
        
        This allows us to run multiple tests which use blueetl in parallel.
        """
        config_path = Path(tmp_path) / 'drifting-gratings' / 'etl' 
        shutil.copytree(
            Path(self.circuit_path).parent / 'simulations' / 'drifting-gratings' / 'etl',
            config_path)
        circuit_model = BBPCircuit(
            self.circuit_path, 
            stand_in_regions=self.stand_in_regions,
            simulation_analysis_configs={'drifting-gratings': config_path / 'config.json'})
        return circuit_model


class TestOnOldNCX(TestOnaCircuit):

    circuit_path = "/gpfs/bbp.cscs.ch/project/proj82/circuits/Isocortex/20191016/sonata/circuit_config.json"

    def test_region_filter_adds_hemisphere(self):
        assert self.circuit_model.cells({terms.REGION: "VISp"}) == set(
            self.circuit.nodes.ids({"region": ["VISp@left", "VISp@right"]})
        )


class TestOnVISp(TestOnaCircuit):
    circuit_path = "/gpfs/bbp.cscs.ch/project/proj148/scratch/V1/sonata/circuit_config.json"

    def test_no_params_gets_all_cells(self):
        assert self.circuit_model.cell_count(pd.DataFrame()).values[0, 0] == len(
            self.circuit.nodes.ids()
        )

    def test_layer_filter_to_int_layer(self):
        assert self.circuit_model.cells({terms.LAYER: "L1"}) == set(
            self.circuit.nodes.ids({"layer": 1})
        )

    def test_layer_filter_translates_l23(self):
        assert self.circuit_model.cells({terms.LAYER: "L23"}) == set(
            self.circuit.nodes.ids({"layer": [2, 3]})
        )

    def test_cell_counts_for_layer(self):
        to_retrieve = pd.DataFrame({terms.LAYER: ["L1", "L23"]})
        cell_counts = self.circuit_model.cell_count(to_retrieve)
        expectations = [
            len(self.circuit.nodes.ids({"layer": 1})),
            len(self.circuit.nodes.ids({"layer": [2, 3]})),
        ]
        pd.testing.assert_frame_equal(
            cell_counts,
            pd.DataFrame(
                {
                    terms.LAYER: ["L1", "L23"],
                    terms.CELL_COUNT: expectations,
                }
            ),
        )

    def test_cell_density(self):
        to_retrieve = pd.DataFrame({terms.LAYER: ["L2", "L3"], terms.REGION: "VISp"})
        cell_densities = self.circuit_model.cell_density(to_retrieve)
        expectations = np.array(
            [
                len(self.circuit.nodes.ids({"layer": 2})),
                len(self.circuit.nodes.ids({"layer": 3})),
            ],
            dtype=np.float64,
        )
        atlas = Atlas.open("/gpfs/bbp.cscs.ch/project/proj82/entities/atlas/ThalNCX/20210531/")
        masks = [
            atlas.get_region_mask("VISp2"),
            atlas.get_region_mask("VISp3"),
        ]
        for i, m in enumerate(masks):
            new = m.raw.copy()
            new[..., : int(new.shape[2] / 2)] = 0
            masks[i] = m.with_data(new)
        vols = np.array([mask.raw.sum() * mask.voxel_volume * 1e-9 for mask in masks])  # um3 to mm3
        expectations /= vols
        pd.testing.assert_frame_equal(
            cell_densities,
            pd.DataFrame(
                {
                    terms.LAYER: ["L2", "L3"],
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

    def test_spiking_class(self):
        cellids = self.circuit_model.cell_ids(pd.DataFrame({terms.SPIKING_CLASS: ["FS", "RS"]}))
        etypes = next(
            self.circuit.nodes.get(properties=["etype"]))[1].etype.unique()
        FS_etypes = [et for et in etypes if "NAC" in et]
        RS_etypes = [et for et in etypes if "NAC" not in et]
        assert set(cellids.set_index(terms.SPIKING_CLASS).loc["FS", terms.CELL_ID])\
                   == set(self.circuit.nodes.ids({"etype": FS_etypes}))
        assert set(cellids.set_index(terms.SPIKING_CLASS).loc["RS", terms.CELL_ID])\
                   == set(self.circuit.nodes.ids({"etype": RS_etypes}))

    def test_cell_count_preserves_order(self):
        counts = self.circuit_model.cell_count(pd.DataFrame({terms.REGION: ["SSP-ll", "VISp"]}))
        exp = pd.DataFrame(
            {
                terms.REGION: ["SSP-ll", "VISp"],
                terms.CELL_COUNT: [0, len(self.circuit.nodes.ids())],
            }
        )
        pd.testing.assert_frame_equal(counts, exp)

    def test_connection_probability(self):
        connprobs = self.circuit_model.connection_probability(
            pd.DataFrame(
                {
                    terms.REGION: ["VISp"],
                    terms.PRESYNAPTIC + terms.LAYER: ["L1"],
                    terms.PRESYNAPTIC + terms.MTYPE: ["NGC"],
                    terms.POSTSYNAPTIC + terms.LAYER: ["L23"],
                    terms.POSTSYNAPTIC + terms.MTYPE: ["PC"],
                }
            )
        )
        pre = self.circuit.nodes.ids({"mtype": ["L1_NGC-DA", "L1_NGC-SA"]})
        post = self.circuit.nodes.ids({"layer": [2, 3], "synapse_class": "EXC"})
        edges = dict(self.circuit.edges.pathway_edges(
            source=pre, target=post, properties=["@source_node", "@target_node"]
        ))['V1_neurons__V1_neurons__chemical_synapse']
        nconns = len(edges.groupby(["@source_node", "@target_node"]).sum())
        exp_npairs = (len(pre) * len(post))
        exp_connprob = nconns / exp_npairs
        assert connprobs[terms.CONNECTION_PROBABILITY].values[0] == exp_connprob
        assert connprobs[terms.SAMPLE_SIZE].values[0] == exp_npairs

    def test_connection_probability_zero(self):
        connprob = self.circuit_model.connection_probability(
            pd.DataFrame({
                terms.MTYPE: ['SBC'], 
                terms.PRESYNAPTIC + terms.LAYER: "L2",
                terms.POSTSYNAPTIC + terms.LAYER: "L6",
                terms.COLUMN_RADIUS: 300
            })
        )
        assert connprob[terms.CONNECTION_PROBABILITY][0] == 0

    def test_central_column(self):
        ids = self.circuit_model.cells(
            {terms.COLUMN_RADIUS: 300, terms.MTYPE: "L4_CHC", terms.REGION: "VISp"}
        )
        assert ids == {
            ("V1_neurons", 99458),
            ("V1_neurons", 99466),
            ("V1_neurons", 99481),
            ("V1_neurons", 99530),
            ("V1_neurons", 99538),
        }
        #   ('V1_neurons', 99504), may be included as well
        #   it is within tolerance

    def test_mtype(self):
        
        def concat_query(*args, **kwargs):
            return pd.concat(
                [df for _, df in self.circuit.nodes.get(*args, **kwargs)]
            )
        assert all(self.circuit_model.mtype()[terms.MTYPE].values ==
                concat_query(properties=['mtype']).mtype.values)
        mtypes = self.circuit_model.mtype(
            pd.DataFrame({
                terms.LAYER: ['L1', 'L23']}))
        expected = pd.concat([
            pd.DataFrame({
                terms.LAYER: 'L1',
                terms.MTYPE: concat_query(
                    {'layer': 1}, properties=['mtype']).mtype.values}),
            pd.DataFrame({
                terms.LAYER: 'L23',
                terms.MTYPE: concat_query(
                    {'layer': [2, 3]}, properties=['mtype']).mtype.values})])\
                    .reset_index(drop=True)
        pd.testing.assert_frame_equal(mtypes, expected)

    def test_intersomatic_distance(self):
        dists = self.circuit_model.intersomatic_distance(
            pd.DataFrame(
                {
                    terms.COLUMN_RADIUS: [300],
                    terms.POSTSYNAPTIC + terms.MTYPE: ["L4_CHC"],
                    terms.PRESYNAPTIC + terms.MTYPE: ["L4_CHC"],
                    terms.REGION: ["VISp"],
                }
            )
        )
        posns = pd.concat(
            [df for _, df in
            self.circuit.nodes.get(
                bp.circuit_ids.CircuitNodeIds.from_tuples(
                    [("V1_neurons", 99458),
                     ("V1_neurons", 99466),
                     ("V1_neurons", 99481),
                     ("V1_neurons", 99530),
                     ("V1_neurons", 99538),
                    ]),
            properties=["x", "y", "z"])])
        displacements = posns.values[np.newaxis, ...] - posns.values[..., np.newaxis, :]
        distances = np.linalg.norm(displacements, axis=-1)
        distances = distances[distances != 0]
        assert np.allclose(np.sort(dists[terms.INTERSOMATIC_DISTANCE].values), np.sort(distances))

    @pyt.mark.parametrize(
        "gene_expression, mtypes",
        (
            [
                "PV",
                [
                    "L6_LBC",
                    "L23_LBC",
                    "L5_LBC",
                    "L4_LBC",
                    "L23_SBC",
                    "L6_SBC",
                    "L4_SBC",
                    "L5_SBC",
                    "L4_NBC",
                    "L23_NBC",
                    "L6_NBC",
                    "L5_NBC",
                    "L6_CHC",
                    "L5_CHC",
                    "L4_CHC",
                    "L23_CHC",
                ],
            ],
            ["Sst", ["L23_MC", "L6_MC", "L5_MC", "L4_MC", "L5_DBC", "L6_DBC", "L23_DBC", "L4_DBC"]],
            ["Vip", ["L23_BP", "L23_BTC", "L4_BP", "L4_BTC", "L5_BP", "L5_BTC", "L6_BP", "L6_BTC"]]
        ),
    )
    def test_gene_expression_filter(self, gene_expression, mtypes):
        assert self.circuit_model.cells(
            {terms.GENE_EXPRESSION: gene_expression}
        ) == set(self.circuit.nodes.ids({"mtype": mtypes}))

    def test_gene_expression_nan(self):
        assert self.circuit_model.cells(
            {terms.GENE_EXPRESSION: np.nan}
        ) == set(self.circuit.nodes.ids())

    def test_num_conns(self):
        parameters = {
            terms.LAYER: "L2",
            terms.REGION: "VISp",
            terms.COLUMN_RADIUS: 10,
            terms.MAX + terms.INTERSOMATIC_DISTANCE: 30
        }

        # 11955 -> 13230
        # 19740 -> 30241
        result1 = self.circuit_model._num_conns(pd.Series(parameters))

        parameters[terms.LAYER] = "L3"
        # 55866 -> 56174
        result2 = self.circuit_model._num_conns(pd.Series(parameters))
        assert ([result1, result2] == [2, 1])

    def testpairs(self):
        result1 = set(
                self.circuit_model.pairs(
                    pd.Series(
                        {
                            terms.LAYER: "L2",
                            terms.REGION: "VISp",
                            terms.COLUMN_RADIUS: 6,
                        }
                    )))
        result2 = set(
                self.circuit_model.pairs(
                    pd.Series(
                        {
                            terms.LAYER: "L3",
                            terms.REGION: "VISp",
                            terms.COLUMN_RADIUS: 6,
                        }
                    )))

        assert result1 == {
            (("V1_neurons", 19740), ("V1_neurons", 11955)),
            (("V1_neurons", 11955), ("V1_neurons", 19740))}
        assert result2 == {
            (("V1_neurons", 81396), ("V1_neurons", 89086)),
            (("V1_neurons", 89086), ("V1_neurons", 81396))}

    @pyt.mark.parametrize(
        "filter_parameters, expected_filtered_pairs",
        (
            [
                {
                    terms.MIN + terms.INTERSOMATIC_DISTANCE: 180,
                },
                [
                    (("V1_neurons", 76712), ("V1_neurons", 81966)),
                    (("V1_neurons", 76712), ("V1_neurons", 89709)),
                    (("V1_neurons", 81966), ("V1_neurons", 76712)),
                    (("V1_neurons", 89709), ("V1_neurons", 76712)),
                ],
            ],
            [
                {
                    terms.MAX + terms.INTERSOMATIC_DISTANCE: 8,
                },
                [
                    (("V1_neurons", 11955), ("V1_neurons", 13230)),
                    (("V1_neurons", 13230), ("V1_neurons", 11955)),
                    (("V1_neurons", 13230), ("V1_neurons", 21211)),
                    (("V1_neurons", 21211), ("V1_neurons", 13230)),
                ],
            ],
            [
                {
                    terms.MIN + terms.INTERSOMATIC_DISTANCE: 100,
                    terms.MAX + terms.INTERSOMATIC_DISTANCE: 102,
                },
                [
                    (("V1_neurons", 96609), ("V1_neurons", 66654)),
                    (("V1_neurons", 66654), ("V1_neurons", 96609)),
                    (("V1_neurons", 81966), ("V1_neurons", 76511)),
                    (("V1_neurons", 76511), ("V1_neurons", 81966)),
                ],
            ],
        ),
    )
    def test_intersomatic_distance_filter(self, filter_parameters, expected_filtered_pairs):

        # all the pairs of L2 cells an pairs of L3 cells, but not pairs of L2/L3
        pairs = self.circuit_model.pairs({
            terms.LAYER: "L2",
            terms.REGION: "VISp",
            terms.COLUMN_RADIUS: 20})\
            + self.circuit_model.pairs({
                terms.LAYER: "L3",
                terms.REGION: "VISp",
                terms.COLUMN_RADIUS: 20})

        filtered_pairs = list(
            self.circuit_model.pairs._intersomatic_distance_filter(
                pairs, filter_parameters
            )
        )
        assert set(filtered_pairs) == set(expected_filtered_pairs)

    def test_connprob_empty_group(self):
        with pyt.warns():
            prob = self.circuit_model.connection_probability(
                pd.DataFrame({terms.LAYER: ['23'],
                              terms.PRESYNAPTIC + terms.MTYPE: ['L23_CHC'],
                              terms.POSTSYNAPTIC + terms.MTYPE: ['L1_LAC']}))
        assert np.isnan(prob[terms.CONNECTION_PROBABILITY]).all()

        with pyt.warns():
            prob = self.circuit_model.connection_probability(
                pd.DataFrame({terms.LAYER: ['23'],
                               terms.PRESYNAPTIC + terms.MTYPE: ['L1_HAC'],
                               terms.POSTSYNAPTIC + terms.MTYPE: ['L23_CHC']}))
        assert np.isnan(prob[terms.CONNECTION_PROBABILITY]).all()

    def test_nsyn_conn(self):
        params = pd.DataFrame({
            terms.PRESYNAPTIC + terms.LAYER: ['L1', 'L2'],
            terms.POSTSYNAPTIC + terms.LAYER: ['L2', 'L1'],
            terms.SYNAPSE_CLASS: 'INH',
            terms.COLUMN_RADIUS: 50})
        measurement = self.circuit_model.synapses_per_connection(params)
        l1tol2 = measurement[measurement[terms.PRESYNAPTIC + terms.LAYER] == 'L1']
        l2tol1 = measurement[measurement[terms.PRESYNAPTIC + terms.LAYER] == 'L2']
        assert set(l1tol2[terms.SYNAPSES_PER_CONNECTION].values) == {
            6, 9, 5}  # L1-> L2
        assert set(l2tol1[terms.SYNAPSES_PER_CONNECTION].values) == {
            19, 11, 17, 12, 17, 22, 9, 15}

    def test_num_syns(self):
        params = pd.DataFrame({
            terms.PRESYNAPTIC + terms.LAYER: ['L1', 'L2'],
            terms.POSTSYNAPTIC + terms.LAYER: ['L2', 'L1'],
            terms.SYNAPSE_CLASS: 'INH',
            terms.COLUMN_RADIUS: 50})
        measurement = self.circuit_model.num_synapses(params)
        assert np.allclose(
            measurement[terms.NUM_SYNAPSES].values,
            [20, 122])

    def test_synapse_class_filter(self):
        assert self.circuit_model.cells({terms.SYNAPSE_CLASS: 'INH'}) ==\
            set(self.circuit.nodes.ids({'synapse_class': 'INH'}))
        assert self.circuit_model.cells({terms.SYNAPSE_CLASS: None}) ==\
            set(self.circuit.nodes.ids())
        assert self.circuit_model.cells({terms.SYNAPSE_CLASS: np.nan}) ==\
            set(self.circuit.nodes.ids())


class TestS1Standin(TestOnaCircuit):
    circuit_path = (
        "/gpfs/bbp.cscs.ch/project/proj83/home/dictus/OVERSAMPLING1.3/circuit_config.json"
    )
    stand_in_regions = {"VISp": "S1HL"}
    
    
    def test_S1_as_VISp(self):
        assert self.circuit_model.cells({terms.REGION: "VISp"}) == set(
            self.circuit.nodes.ids({"region": "S1HL"})
        )

    def test_S1_firing_rate(self, tmp_path):

        params = pd.DataFrame(
            {
                terms.VISUAL_STIMULUS: 'sinusoidal grating',
                terms.STIM_ORIENTATION: [90, 270],
                terms.LAYER: "L2",
                terms.MTYPE: "L23_CHC",
                terms.REGION: "VISp",
            }
        )

        circuit_model = self.temporary_circuit_model(tmp_path)
        fr = circuit_model.firing_rate(params).etl.q({terms.CELL_ID: [('All', 3046969)]})
        expectation = pd.DataFrame(
            {
                terms.VISUAL_STIMULUS: 'sinusoidal grating',
                terms.STIM_ORIENTATION: [90] * 11 + [270] * 11,
                terms.LAYER: "L2",
                terms.MTYPE: "L23_CHC",
                terms.REGION: "VISp",
                terms.CELL_ID: [('All', 3046969)] * 22,
                terms.TRIAL_ID: list(range(22, 33)) + list(range(66, 77)),
                terms.FIRING_RATE: [
                    7.333333333333333,
                    6.666666666666667,
                    7.333333333333333,
                    6.666666666666667,
                    7.333333333333333,
                    6.666666666666667,
                    7.333333333333333,
                    7.333333333333333,
                    7.333333333333333,
                    7.333333333333333,
                    7.333333333333333,
                    7.333333333333333,
                    6.666666666666667,
                    7.333333333333333,
                    7.333333333333333,
                    7.333333333333333,
                    7.333333333333333,
                    7.333333333333333,
                    6.666666666666667,
                    7.333333333333333,
                    7.333333333333333,
                    7.333333333333333,
                ],
            }
        )
        pd.testing.assert_frame_equal(
            fr.reset_index(drop=True), expectation.reset_index(drop=True),
            check_dtype=False)


    def test_S1_orientation_selectivity(self, tmp_path):
        stim = pd.DataFrame(
            {terms.STIM_ORIENTATION: [0, 90],
             terms.VISUAL_STIMULUS: 'sinusoidal grating'})
        params = pd.DataFrame(
            {
                terms.STIMULUS: stim.pointer(),
                terms.LAYER: ["L2"],
                terms.MTYPE: ["L23_CHC"],
                terms.REGION: ["VISp"]
            }
        )
        osi = self.temporary_circuit_model(tmp_path).orientation_selectivity(params)

        exp = pd.DataFrame(
            {
                terms.STIMULUS: stim.pointer(),
                terms.LAYER: ["L2"] * 6,
                terms.MTYPE: ["L23_CHC"] * 6,
                terms.REGION: ["VISp"] * 6,
                terms.CELL_ID: [
                    ('All', gid-1) for gid in [3046970, 3047292, 3047577, 3047955, 3048443, 3048554]],
                terms.ORIENTATION_SELECTIVITY: [0.02, 0.007, 0.08, 0.01, 0.03, 0],
            }
        ).set_index(terms.CELL_ID).sort_index(axis=1)
        assert len(osi) == 18
        pd.testing.assert_frame_equal(
            exp, 
            osi.set_index(terms.CELL_ID).loc[exp.index].sort_index(axis=1), atol=0.01)


class TestonThal(TestOnaCircuit):

    circuit_path = (
        "/gpfs/bbp.cscs.ch/project/proj82/circuits/Thalamus/20220125/sonata/circuit_config.json"
    )

    def test_region_filter_passes_region(self):
        assert self.circuit_model.cells({terms.REGION: "RT"}) == set(
            self.circuit.nodes.ids({"region": "RT"})
        )

    def test_region_filter_finds_subregions(self):
        assert self.circuit_model.cells({terms.REGION: "LGd"}) == set(
            self.circuit.nodes.ids({"region": ["LGd", "LGd-sh", "LGd-co", "LGd-ip"]})
        )


class TestinO1NoAtlas(TestOnaCircuit):

    circuit_path = (
        "/gpfs/bbp.cscs.ch/project/proj82/scratch/home/arnaudon/O1_synthesis"
        "/sonata/struct_circuit_config.json")

    def test_column_radius_works_without_atlas(self):
        with pyt.warns(match="assuming O1"):
            assert set(self.circuit_model.cells(
                {terms.MTYPE: 'L23_CHC',
                 terms.COLUMN_RADIUS: 75})) == {
                     ('O1_neurons', 20693), ('O1_neurons', 20705), ('O1_neurons', 120175)}

    def test_O1_region_is_irrelevant(self):
        allids = self.circuit.nodes.ids()
        assert set(self.circuit_model.cells({
            terms.REGION: 'VISp'})) == set(allids)
        assert set(self.circuit_model.cells({
            terms.REGION: 'SSp-ll'})) == set(allids)

class TestOnProjVisp(TestOnaCircuit):
    
    circuit_path = "/gpfs/bbp.cscs.ch/project/proj148/scratch/circuits/20230329/lgn/20230917/circuit_config.json"


    def test_gets_projection_nodes(self):
        # note that this only works because I set the "region" value in the projection nodes
        nodes = self.circuit_model.cells({terms.REGION: "LGd"})
        assert len(nodes) == 24500

    def test_projection_nodes_filtered_out_when_invalid(self):
        should_be_cortical = self.circuit_model.cells({terms.SPIKING_CLASS: "FS"})
        assert all([node[0] == "V1_neurons" for node in should_be_cortical])
        
    def test_response_correlation(self):
        parameters = pd.DataFrame({
            terms.VISUAL_STIMULUS: 'natural-images',
            terms.LAYER: 'L1',
            terms.COLUMN_RADIUS: [50],
            terms.INCLUDE_UNCONNECTED: True
        })
        rcorr = self.circuit_model.response_correlation(parameters)
        # TODO: this test is really shit
        assert rcorr[terms.CELL_ID] == self.circuit_model.pairs(parameters.loc[0])
        assert terms.RESPONSE_CORRELATION in rcorr

    def test_fr_with_tf(self):
        parameters = pd.DataFrame({
            terms.VISUAL_STIMULUS: 'sinusoidal grating',
            terms.LAYER: "L1",
            terms.STIM_ORIENTATION: [0],
            terms.TEMPORAL_FREQUENCY: 2
        })
        rates = self.circuit_model.firing_rate(parameters)
        cells = self.circuit.nodes['V1_neurons'].ids({'layer': 1})
        with MultiAnalyzer.from_config(json.loads(
                Path("/gpfs/bbp.cscs.ch/project/proj148/scratch/circuits/20230329/lgn/20230917/simulations/drifting-gratings/etl/config.json").read_text()),
                "/gpfs/bbp.cscs.ch/project/proj148/scratch/circuits/20230329/lgn/20230917/simulations/drifting-gratings/etl/cache") as ana:
            exp_rates = ana.spikes.feaures.by_gid.df.etl.q(
                {'gid': cells,
                 'window': 'stimulus',
                 vissim.DRIFT_SPEED: 0.04,
                 vissim.ORIENTATION: 0})['mean_firing_rates_per_second']
        pd.testing.assert_series_equal(
            rates[terms.FIRING_RATE].sort_values(),
            exp_rates.sort_values())


class TestOnProjVisp(TestOnaCircuit):
    
    circuit_path = "/gpfs/bbp.cscs.ch/project/proj148/scratch/circuits/20230329/sonata/circuit_config.json"
    

    def test_fraction_innervated_prob_1(self):
        parameters = pd.DataFrame({
            terms.POSTSYNAPTIC + terms.MTYPE: ["PC"],
            terms.POSTSYNAPTIC + terms.LAYER: ["L2"],
            terms.REGION: "VISp",
            terms.PRESYNAPTIC + terms.SYNAPSE_CLASS: "INH",
            terms.PRESYNAPTIC + terms.LAYER: "L2",
            #terms.COLUMN_RADIUS: 150
        })
        out = self.circuit_model.fraction_innervated(parameters)
        expected = parameters.copy()
        expected[terms.FRACTION_INNERVATED] = 0.9833
        pd.testing.assert_frame_equal(out, expected, atol=1e-3)

    def test_fraction_innervated_projection(self):
        parameters = pd.DataFrame({
            terms.PRESYNAPTIC + terms.REGION: "LGd",
            terms.POSTSYNAPTIC + terms.REGION: "VISp",
            terms.POSTSYNAPTIC + terms.LAYER: ["L1"],
            terms.POSTSYNAPTIC + terms.COLUMN_RADIUS: 100
        })
        out = self.circuit_model.fraction_innervated(parameters)
        expected = parameters.copy()
        ## cells in question are [5262, 185, 3544, 2830, 4743, 728, 3196, 1695, 3095, 2314, 1359, 2143, 1542, 4663, 2991, 3824, 3049, 2808, 5569, 419, 239, 2341, 1807, 3366, 2045, 2884, 1752, 3857, 4171, 4662, 2636, 5516, 964, 3237, 787, 5107, 3432, 5180, 5479, 85, 2489, 2196, 1778, 1482, 4978]

        expected[terms.FRACTION_INNERVATED] = 1.
        pd.testing.assert_frame_equal(out, expected, atol=1e-3)

def test_finds_atlas_without_CircuitConfig():
    assert BBPCircuit(
        "/gpfs/bbp.cscs.ch/project/proj148/scratch/circuits/20230329/sonata/circuit_config.json"
    ).atlas
