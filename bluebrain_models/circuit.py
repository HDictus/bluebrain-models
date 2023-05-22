"""Methods for models of brain circuits."""
import logging
import time
import warnings
from itertools import chain, product
from pathlib import Path
from typing import Iterable, List, Tuple

import bluepysnap as bp
import numpy as np
import pandas as pd
import tqdm
from analysis_neuro import terms
from analysis_neuro.mtypes import resolve
from vision_analyses import terms as vissim
from lazy import lazy
from blueetl.analysis import Analyzer
from blueetl.cache import CacheError
from bluebrain_models.features import firing_rates_to_OSI
from bluebrain_models.atlas import BBPAtlas


logger = logging.getLogger(__name__)


class ParameterWarning(Warning):
    """Warning for parameters."""


def _extract_prefixed(dataframe, prefix):
    """Get columns of a dataframe which are prefixed with prefix."""
    deprefixed = {
        col.split(prefix)[1]: dataframe[col] for col in dataframe.keys() if col.startswith(prefix)
    }
    if isinstance(dataframe, pd.DataFrame):
        return pd.DataFrame(deprefixed)
    return pd.Series(deprefixed)


CELL_PARAMETERS = {
    term: term.description
    for term in [
        terms.LAYER,
        terms.REGION,
        terms.MTYPE,
        terms.COLUMN_RADIUS,
        terms.SPIKING_CLASS,
        terms.SYNAPSE_CLASS,
        terms.GENE_EXPRESSION,
    ]
}


SIM_PARAMS = {
    term: term.description
    for term in [terms.START_TIME, terms.END_TIME, terms.VISUAL_STIMULUS, terms.STIM_ORIENTATION]
}


SUPPORTED_PARAMS = {**CELL_PARAMETERS, **SIM_PARAMS}


PARAMS_DESCRIPTION = "\n".join(": ".join([name, desc]) for name, desc in CELL_PARAMETERS.items())

SIM_PARAMS_DESCRIPTION = "\n".join(": ".join([name, desc]) for name, desc in SIM_PARAMS.items())

PARAMETER_DOCSTRING = f"""
parameters is a dataframe where each column corresponds to a measurement parameter.
The parameter names are found in analysis_neuro.terminology
All parameters are optional, and all can be combined.
Additional parameters may be passed but will be ignored with a warning.

Both of the following examples are valid:

|MTYPE|LAYER|
|   PC|  L23|
|   BC|  L4 |

|COLUMN_RADIUS|REGION|
|          100|SSp-ll|
|          100|SSp-hl|


The parameters presently supported are:
{PARAMS_DESCRIPTION}
"""

CONN_PARAMETER_DOCSTRING = f"""
{PARAMETER_DOCSTRING}

Additionally, parameters may be prefixed to indicate that they
apply to the pre or post synaptic cell population.
For example:

|POSTSYNAPTIC+MTYPE|PRESYNAPTIC+LAYER|
|            L23_PC|              L5 |
"""

SIM_PARAMS_DOCSTRING = f"""
{PARAMETER_DOCSTRING}
{SIM_PARAMS_DESCRIPTION}
"""


# i know, we gotta split it up
# pylint: disable=too-many-instance-attributes
class BBPCircuit:
    """A model representing (part of) a rodent brain."""

    # pylint: disable=too-many-arguments
    def __init__(
        self,
        config_path,
        label="model",
        use_campaign=None,
        stand_in_regions=None,
        use_target="Mosaic",
    ):
        """Initialize from a path to config.json."""
        self._circuit = bp.Circuit(config_path)
        self.config_path = config_path
        self.label = label
        self._columns = {}
        self._cell_groups = {}
        self._stand_in_regions = stand_in_regions
        self._etypes_by_spiking_class = None

        if use_campaign is not None:
            self._use_campaign(use_campaign, use_target)

        self._cell_filters = {
            terms.LAYER: self._layer_filter,
            terms.REGION: self._region_filter,
            terms.MTYPE: self._mtype_filter,
            terms.COLUMN_RADIUS: self._column_radius_filter,
            terms.SPIKING_CLASS: self._spiking_class_filter,
            terms.GENE_EXPRESSION: self._gene_expression_filter,
            terms.SYNAPSE_CLASS: self._synapse_class_filter,
        }

        self._edge_filters = {
            terms.MAX + terms.INTERSOMATIC_DISTANCE: self._intersomatic_distance_filter,
            terms.MIN + terms.INTERSOMATIC_DISTANCE: self._intersomatic_distance_filter,
        }
        for k in self._cell_filters:
            assert (
                k in SUPPORTED_PARAMS
            ), f"parameter {k} is undocumented: add it to SUPPORTED_PARAMS"

        def ignore_param(simulations, _):
            """For now we just assume this param matches all sims."""
            return simulations

        self._sim_filters = {
            terms.VISUAL_STIMULUS: ignore_param,
            terms.START_TIME: ignore_param,
            terms.END_TIME: ignore_param,
            terms.STIM_ORIENTATION: self._stim_orientation_filter,
        }

    def _synapse_class_filter(self, params: dict):
        return self._circuit.nodes.ids({"synapse_class": params[terms.SYNAPSE_CLASS]})

    def mtype(self, params=None):
        """Get the mtypes of cells satisfying parameters."""
        if params is None:
            grp = self._circuit.nodes.get(properties=["mtype"])
            return pd.DataFrame({terms.MTYPE: grp["mtype"].values})

        ids = self.cell_ids(params)
        grp = self._circuit.nodes.get(
            bp.circuit_ids.CircuitNodeIds.from_tuples(list(ids[terms.CELL_ID])),
            properties=["mtype"],
        )
        return ids[params.columns].assign(**{terms.MTYPE: grp["mtype"].values})

    def _stim_orientation_filter(self, simulations, params) -> pd.DataFrame:
        """Return those simulations with the stim orientation in params."""
        return simulations[simulations[vissim.ORIENTATION] == params[terms.STIM_ORIENTATION]]

    def _spiking_class_filter(self, params: dict):
        """Get cells of the given spiking class.

        Assumes all FS cells have a NAC etype and all other etypes are RS.
        """
        if self._etypes_by_spiking_class is None:
            all_etypes = self._circuit.nodes.get(properties=["etype"]).etype.unique()
            self._etypes_by_spiking_class = {
                "FS": [et for et in all_etypes if "NAC" in et],
                "RS": [et for et in all_etypes if "NAC" not in et],
            }
        spiking_class = params[terms.SPIKING_CLASS]
        return self._circuit.nodes.ids({"etype": self._etypes_by_spiking_class[spiking_class]})

    def _column_radius_filter(self, param: dict):
        """Filter cells in a column of a given radius, centered on a region.

        requires both REGION and COLUMN_RADIUS from analysis_neuro.terminology
        to be in param.
        """
        if terms.REGION not in param:
            column_id = param[terms.COLUMN_RADIUS]
            neurons = self._circuit.nodes.ids()
        else:
            column_id = (param[terms.REGION], param[terms.COLUMN_RADIUS])
            if column_id in self._columns:
                return self._columns[column_id]
            neurons = self._region_filter(param)
        positions = self._circuit.nodes.get(neurons, properties=["x", "y", "z"])
        center = positions.mean(axis=0)
        # pylint: disable=protected-access
        if self.atlas is None:
            direction_vector = np.array([0, 1, 0])
        else:
            direction_vector = self.atlas._direction_vectors().lookup(center.values)

        displacements = positions - center

        parallel_component = (
            np.dot(displacements, direction_vector)[:, np.newaxis] * direction_vector[np.newaxis, :]
        )
        perpendicular_component_size = np.linalg.norm(displacements - parallel_component, axis=-1)
        in_column = perpendicular_component_size < param[terms.COLUMN_RADIUS]
        ids = positions[in_column].index
        self._columns[column_id] = ids
        return ids

    def _layer_filter(self, params: dict):
        """Return cells corresponding to the layer parameter in params."""
        if params[terms.LAYER] == "L23":
            layer = [2, 3]
        else:
            layer = int(params[terms.LAYER][1])
        return self._circuit.nodes.ids({"layer": layer})

    def _region_filter(self, params: dict):
        """Return cells corresponding to the region parameter in params."""
        # pylint: disable=protected-access
        if self.atlas is None:
            # an O1 circuit doesn't have a 'region'
            return self._circuit.nodes.ids()
        region = params[terms.REGION]
        if self._stand_in_regions is not None:
            region = self._stand_in_regions.get(region, region)
        subregions = self.atlas._subregion_acronyms(region)

        if self._appended_hemisphere:
            subregions = [subregion + "@left" for subregion in subregions] + [
                subregion + "@right" for subregion in subregions
            ]
        ids = self._circuit.nodes.ids({"region": subregions})
        return ids

    def _mtype_filter(self, params: dict):
        """Return cells corresponding to the mtype parameter in params."""
        query = {"mtype": list(resolve(params[terms.MTYPE]))}
        return self._circuit.nodes.ids(query)

    def _gene_expression_filter(self, params: dict):
        """!!! THIS IS NOT A FULL IMPLEMENTATION !!!

        Get cells of the given gene expression.

        Assumes all PV expressing cells are either basket (LBC, SBC, NBC) or chandelier (ChC) cells.
        Assumes all Sst expressing cells are martinotti cells (MC) or double-bouquet cells (DBCs).
        """
        logger.info("Using incomplete implementation of the gene expression filter.")

        gene_mtype = {
            "PV": ["LBC", "SBC", "NBC", "CHC"],
            "Sst": ["MC", "DBC"],
        }

        try:
            query = {
                "mtype": list(
                    chain.from_iterable(
                        resolve(mtype) for mtype in gene_mtype[params[terms.GENE_EXPRESSION]]
                    )
                )
            }
        except KeyError as error:
            raise ValueError("Gene expression filter is not fully implemented.") from error

        return self._circuit.nodes.ids(query)

    def _intersomatic_distance_filter(
        self,
        cell_id_pairs: List[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]],
        presynaptic_parameters: pd.Series,
    ) -> Iterable[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]]:
        """Get cells with certain intersomatic distance."""
        cell_id_pairs = list(cell_id_pairs)
        distances = self._get_intersomatic_distance(cell_id_pairs)

        # parameters for intersomatic distance are duplicated
        # in `presynaptic_parameters` and `postsynaptic_parameters`
        if (
            terms.MIN + terms.INTERSOMATIC_DISTANCE in presynaptic_parameters
            and terms.MAX + terms.INTERSOMATIC_DISTANCE in presynaptic_parameters
        ):

            def comparator(distance: float):
                return np.logical_and(
                    presynaptic_parameters[terms.MIN + terms.INTERSOMATIC_DISTANCE]
                    <= distance,
                    distance
                    <= presynaptic_parameters[terms.MAX + terms.INTERSOMATIC_DISTANCE]
                )

        elif terms.MIN + terms.INTERSOMATIC_DISTANCE in presynaptic_parameters:

            def comparator(distance: float):
                return distance >= presynaptic_parameters[terms.MIN + terms.INTERSOMATIC_DISTANCE]

        elif terms.MAX + terms.INTERSOMATIC_DISTANCE in presynaptic_parameters:

            def comparator(distance: float):
                return distance <= presynaptic_parameters[terms.MAX + terms.INTERSOMATIC_DISTANCE]

        within_range = comparator(distances)
        return [pair for pair, is_in_range in zip(cell_id_pairs, within_range) if is_in_range]

    @lazy
    def _is_paxinos_watson(self):
        return "S1HL" in self._circuit.nodes.get()["region"].unique()

    @lazy
    def atlas(self):
        """Atlas associated with this circuit.

        Atlas access via the bluepysnap circuit is coming
        Until then, assume we can use the latest ccfv3 atlas for geometric data
        """
        ccpath = Path(self.config_path).parent / "CircuitConfig"
        if not ccpath.exists():
            ccpath = ccpath.parent.parent / "CircuitConfig"
        if ccpath.exists():
            with open(ccpath, "r", encoding="utf8") as confile:
                for line in confile.readlines():
                    line = line.strip()
                    if line.startswith("Atlas "):
                        path = line.split("Atlas ")[1].strip()
                        return BBPAtlas(path)

        if (Path(self.config_path).parent.parent / ".atlas").exists():
            return BBPAtlas(Path(self.config_path).parent.parent / ".atlas")
        # unable to find specific atlas for circuit, assume is O1
        warnings.warn("No atlas found: assuming O1 geometry", Warning)
        return None

    def _use_campaign(self, path: str, target: str = "Mosaic"):
        """Make this model exclusively use the provided simulation campaign."""
        self._campaign_path = path
        self._campaign_target = target
        self._cache_dir = path

    def _create_analyzer(self, parameters, campaign_path=None):
        if campaign_path is None and self._campaign_path is None:
            raise NotImplementedError(
                "Specify a campaign to use with this circuit model. "
                " finding campaigns automatically is not yet supported"
            )
        timewindows = sorted(
            list({tuple(win) for win in parameters[[terms.START_TIME, terms.END_TIME]].values})
        )
        windows = {
            "win" + "_".join([str(mn), str(mx)]): {"bounds": [int(mn), int(mx)]}
            for mn, mx in timewindows
        }
        winstring = "".join(windows.keys())
        if self._cache_dir is None:
            cache_dir = (
                Path(self._campaign_path).parent / f"rates_{self._campaign_target}_{winstring}"
            )
        else:
            cache_dir = str(Path(self._cache_dir))

        config = {
            "simulation_campaign": self._campaign_path,
            "output": str(cache_dir),
            "extraction": {
                "neuron_classes": {"All": {}},
                # As blueetly uses pyyaml, numpy types need to be converted to base python types
                # below, np.int16 to int
                "windows": windows,
                "limit": None,
                "target": self._campaign_target,
            },
            "analysis": {
                "features": [
                    {
                        "type": "multi",
                        "groupby": [
                            "simulation_id",
                            "circuit_id",
                            "neuron_class",
                            "window",
                        ],
                        "function": (
                            "blueetl.external.bnac.calculate_features" ".calculate_features_multi"
                        ),
                        "params": {"export_all_neurons": True},
                    }
                ]
            },
        }
        elapsed = 0
        interval = 2
        timeout = 60

        latest_ce = None
        while elapsed < timeout:
            try:
                analyzer = Analyzer(config)
                analyzer.extract_repo()
                analyzer.calculate_features()
                return analyzer
            except CacheError as cache_error:
                elapsed += interval
                time.sleep(interval)
                latest_ce = cache_error
        raise IOError("Timeout trying to access cache: " + str(latest_ce))

    @lazy
    def _appended_hemisphere(self):
        example = self._circuit.nodes.get(1, properties=["region"]).iloc[0, 0]
        return "@left" in example or "@right" in example

    @lazy
    def _hemispheres(self):
        example = self._circuit.nodes.get(properties=["hemisphere"])["hemisphere"]
        return example.unique()

    def cell_count(self, parameters: pd.DataFrame):
        """Measure the total number of cells satisfying the parameters.

        parameters determine which cells are included
        {PARAMETER_DOCSTRING}

        Returns:
           a dataframe of the same form as parameters with an added column
           terms.CELL_COUNT containing cell counts for each parameter combination.
        """
        if parameters is None or len(parameters.columns) == 0:
            ids = self.cell_ids(None)
            return pd.DataFrame({terms.CELL_COUNT: ids.shape[0]}, index=[0])
        cell_count = parameters.copy()
        cell_count[terms.CELL_COUNT] = 0
        paramcols = list(parameters.columns)
        indexed = cell_count.set_index(paramcols)
        ids = self.cell_ids(parameters)
        nonzero_counts = ids.groupby(paramcols)["gid"].nunique()
        indexed.loc[nonzero_counts.index, terms.CELL_COUNT] = nonzero_counts
        return indexed.reset_index()

    def _cell_ids(self, row):
        identifier = tuple(row.items())
        if identifier in self._cell_groups:
            return self._cell_groups[identifier]

        currids = set(self._circuit.nodes.ids())
        for param in row.keys():
            if param not in SUPPORTED_PARAMS:
                warnings.warn(
                    ParameterWarning(
                        f"unknown parameter {param}. ignoring.\n"
                        "Assumption: all cells in the model satisfy"
                        f" the requirement {param}: {row[param]}"
                    )
                )
                continue
            if param in self._cell_filters:
                filtered = set(self._cell_filters[param](row))
                currids = filtered.intersection(currids)
        self._cell_groups[identifier] = currids
        if len(currids) == 0:
            warnings.warn(f"empty cell group: {identifier}", Warning)
        return currids

    def cell_ids(self, parameters: pd.DataFrame):
        """Retrieve the unique cell ids for each set of parameters.

        parameters determine which cells are included
        {PARAMETER_DOCSTRING}

        Returns:
           DataFrame of the form of parameters with a new column CELL_ID
              and the corresponding parameters for each id.
              if an id is included in more than one parameter set,
              it is repeated as necessary.
        """
        ids = set(self._circuit.nodes.ids())
        if parameters is None or len(parameters.columns) == 0:
            return pd.DataFrame({"gid": list(ids)})
        data = []
        for _, row in parameters.iterrows():
            currids = self._cell_ids(row)
            data.append(pd.DataFrame({**{terms.CELL_ID: list(currids)}, **row}))
        return pd.concat(data).reset_index(drop=True)

    def region_volume(self, parameters: pd.DataFrame):
        """Return the volume in mm^-3 of the regions described in parameters.

        parameters is a DataFrame where each column represents a parameter and each
        row the values of these parameters for a particular measurement. for example:
          |REGION||LAYER|
          |  VISp|   L23|
          |SSP-ll|    L4|

        The parameters are found in analysis_neuro.terminology, presently supported
        are REGION and LAYER

        Returns:
          a DataFrame of the form of parameters with a new column REGION_VOLUME
          where the value is the volume of the region specified by that row in mm^3
          e.g.
             |REGION||LAYER|REGION_VOLUME|
             |  VISp|   L23|          200|
             |SSP-ll|    L4|          120|

        """
        if terms.HEMISPHERE not in parameters and len(self._hemispheres) == 1:
            return self.atlas.region_volume(
                parameters.assign(**{terms.HEMISPHERE: self._hemispheres[0]})
            )
        return self.atlas.region_volume(parameters)

    def cell_density(self, parameters: pd.DataFrame):
        """Return the density of cells described by parameters.

        parameters describe the regions and cell types to be measured
        {PARAMETERS_DOCSTRING}

        Returns:
          a Daaframe
        """
        volume = self.region_volume(parameters)
        cell_count = self.cell_count(parameters)
        density = cell_count[terms.CELL_COUNT] / volume[terms.REGION_VOLUME]
        return parameters.assign(**{terms.CELL_DENSITY: density})

    def _pre_post_params(self, parameters: pd.Series):
        common_params = [
            col
            for col in parameters.keys()
            if not (col.startswith(terms.PRESYNAPTIC) or col.startswith(terms.POSTSYNAPTIC))
        ]

        pre_params = _extract_prefixed(parameters, terms.PRESYNAPTIC)
        post_params = _extract_prefixed(parameters, terms.POSTSYNAPTIC)
        for column in common_params:
            pre_params[column] = parameters[column]
            post_params[column] = parameters[column]
        return pre_params, post_params

    def _filter_pairs(self, params: pd.Series):
        pre, post = self._pre_post_params(params)
        pre_ids, post_ids = self._cell_ids(pre), self._cell_ids(post)
        selected_edge_filters = {
            filter for term, filter in self._edge_filters.items() if term in params.keys()
        }
        pairs = (
            (pre_cell_id, post_cell_id)
            for pre_cell_id, post_cell_id in product(pre_ids, post_ids)
            if pre_cell_id != post_cell_id
        )
        for edge_filter in selected_edge_filters:
            pairs = edge_filter(pairs, params)
        return list(pairs)

    def _num_pairs(self, params: pd.Series):
        if any(p in self._edge_filters for p in params.keys()):
            return len(self._filter_pairs(params))

        pre, post = self._pre_post_params(params)
        return len(self._cell_ids(pre)) * len(self._cell_ids(post))

    def _edges(
            self,
            pre: Iterable[Tuple[str, int]],
            post: Iterable[Tuple[str, int]]
    ):
        """Get the edges for given pre and post cells."""
        if len(pre) == 0 or len(post) == 0:
            return pd.DataFrame(
                columns=["@source_node", "@target_node", "population", "edge_ids"]
            ).set_index(["population", "edge_ids"])

        src = bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in pre])
        tgt = bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in post])
        edge_ids = self._circuit.edges.pathway_edges(
            source=src, target=tgt, properties=["@source_node", "@target_node"]
        )
        return edge_ids

    def _connections(self, params: pd.Series):
        pre, post = self._pre_post_params(params)
        pre_ids, post_ids = self._cell_ids(pre), self._cell_ids(post)
        conns = self._edges(pre_ids, post_ids).reset_index().groupby(
            ['@source_node', '@target_node'])['edge_ids'].count()
        if any(p in self._edge_filters for p in params.keys()):
            pairs = self._filter_pairs(params)
            pairs_ids_only = [(pre[1], post[1]) for pre, post in pairs]
            conns = conns[conns.index.isin(pairs_ids_only)]
        return conns

    def _num_conns(self, params: pd.Series):
        conns = self._connections(params)
        return len(conns)

    def connection_probability(self, parameters: pd.DataFrame):
        """Return connection probability along pathways defined by parameters.

        parameters describe the pre and post synaptic cell populations to measure
        connection probability between.
        {CONN_PARAMETER_DOCSTRING}

        Returns:
          a Dataframe of the form of parameters with an additional column
          CONNECTION_PROBABILITY, one value between 0 and 1 for each row
        """
        connprob = []
        for _, row in parameters.iterrows():
            num_pairs = self._num_pairs(row)
            connections = self._connections(row)
            if num_pairs == 0:
                connprob.append(np.nan)
            else:
                connprob.append(len(connections) / num_pairs)

        return parameters.assign(
            **{terms.CONNECTION_PROBABILITY: connprob, terms.SAMPLE_SIZE: num_pairs}
        )

    def synapses_per_connection(self, parameters: pd.DataFrame):
        """Return number of synapses for each connection.

        Parameters describe the pre and post synaptic cell populations to measure
        connections between.
        {CONN_PARAMETER_DOCSTRING}

        Returns:
          a DataFrame containing one row per connection and a column with the number of synapses.
          Each row also contains the parameter values to which the measurement corresponds.
        """
        frames = []
        for _, params in parameters.iterrows():
            connections = self._connections(params)
            if len(connections) == 0:
                connections = [np.nan]

            frames.append(
                pd.DataFrame(
                    {terms.SYNAPSES_PER_CONNECTION: connections, **params})
            )
        return pd.concat(frames, axis=0).reset_index(drop=True)

    def num_synapses(self, parameters: pd.DataFrame):
        """Return the total number of synapses along the requested pathways.

        parameters describe the pathways to analyze:
        {CONN_PARAMETER_DOCSTRING},

        Returns:
          a DataFrame of the same form as parameters, with an added column for
          the number of synapses.
        """
        nsyn_conn = self.synapses_per_connection(parameters)
        return (
            nsyn_conn.groupby(list(parameters.columns))[terms.SYNAPSES_PER_CONNECTION]
            .sum()
            .reset_index()
            .rename(columns={terms.SYNAPSES_PER_CONNECTION: terms.NUM_SYNAPSES})
        )

    def _cell_positions(self, ids):
        return self._circuit.nodes.get(
            bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in ids]),
            properties=["x", "y", "z"],
        )

    def _get_intersomatic_distance(
        self, cell_id_pairs: Iterable[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]]
    ):
        pre_cell_ids = list(set(cell_id for cell_id, _ in cell_id_pairs))
        post_cell_ids = list(set(cell_id for _, cell_id in cell_id_pairs))

        pre_positions = self._cell_positions(pre_cell_ids)
        post_positions = self._cell_positions(post_cell_ids)

        distances = np.linalg.norm(
            pre_positions.values[..., np.newaxis, :] - post_positions.values[np.newaxis], axis=-1
        )
        pre_indices = {cell_id: index for index, cell_id in enumerate(pre_positions.axes[0])}
        post_indices = {cell_id: index for index, cell_id in enumerate(post_positions.axes[0])}
        index = ([pre_indices[pre] for pre, _ in cell_id_pairs],
                 [post_indices[post] for _, post in cell_id_pairs])
        return distances[index]

    def intersomatic_distance(self, parameters: pd.DataFrame):
        """Return the distances between pairs of cells.

        parameters describe the cell populations to measure distances between.
        {CONN_PARAMETER_DOCSTRING}

        Returns:
           a DataFrame with all columns in parameters and INTERSOMATIC_DISTANCE
           one row for each measured pair of cells.
        """
        frames = []
        for i, params in parameters.iterrows():
            params = parameters.loc[i]
            pairs = self._filter_pairs(params)
            distances = self._get_intersomatic_distance(pairs)
            frames.append(pd.DataFrame({**params, **{terms.INTERSOMATIC_DISTANCE: distances}}))
        return pd.concat(frames)

    def _simulation_ids(self, params, analyzer):
        repo = analyzer.repo
        sims = repo.simulations.df
        for param, value in params.items():
            if param not in SUPPORTED_PARAMS:
                warnings.warn(
                    ParameterWarning(
                        f"unknown parameter {param}. ignoring.\n"
                        "Assumption: all simulation satisfy"
                        f" the requirement {param}: {value}"
                    )
                )
                continue
            if param in self._sim_filters:
                sims = self._sim_filters[param](sims, params)
        return sims["simulation_id"]

    def _unravel_tuple_column(self, parameters, column):
        """Create new rows for every tuple value in column.

        parameters is a dataframe and column is a column header, where that column
        contains tuples. e.g.

        | something | orientation |
        | 'a'      | (1, 2, 3)   |
        | 'b'      | (3, 4, 5)   |

        create a new row for each entry in each tuple, e.g.

        | something | orientation |
        | 'a'       | 1           |
        | 'a'       | 2           |
        | 'a'       | 3           |
        | 'b'       | 3           |
        | 'b'       | 4           |
        | 'b'       | 5           |
        """
        othercols = [c for c in parameters if c != column]
        return pd.DataFrame(
            [
                {**row[othercols], **{column: val}}
                for _, row in parameters.iterrows()
                for val in row[column]
            ]
        )

    def firing_rate(self, parameters):
        """Measure the firing rates of cells.

        {SIM_PARAMS_DOCSTRING}

        Returns a DataFrame with the parameters, ids for trials and cells
        """

        def _index_simulations_and_cells(dataframe, sim_ids, cell_ids):
            sims = dataframe.reset_index().set_index("simulation_id").loc[sim_ids].reset_index()
            intids = [id_[1] for id_ in cell_ids]
            cells = sims.set_index("gid").loc[np.intersect1d(intids, sims["gid"].unique())]
            return cells.reset_index()

        with self._create_analyzer(parameters) as analyzer:
            frames = []
            for _, params in tqdm.tqdm(parameters.iterrows(), total=parameters.shape[0]):
                simids = self._simulation_ids(params, analyzer)
                cellids = self._cell_ids(params)
                cell_features = _index_simulations_and_cells(
                    analyzer.features.by_gid.df, simids, cellids
                )

                data = {k: [v for _ in range(cell_features.shape[0])] for k, v in params.items()}
                data[terms.FIRING_RATE] = cell_features.mean_firing_rates_per_second.values
                data[terms.CELL_ID] = cell_features["gid"]
                data[terms.TRIAL_ID] = cell_features["simulation_id"]
                frames.append(pd.DataFrame(data))

        return pd.concat(frames, axis=0)

    def orientation_selectivity(self, parameters: pd.DataFrame):
        """Measure the orientation selectivity index of cells wrt. a stimulus.

        {SIM_PARAMS_DOCSTRING}

        for orientation selectivity, stimulus orientation must be tuples indicating
        the orientations compared to establish selectivity.
        """
        required_rates = self._unravel_tuple_column(parameters, terms.STIM_ORIENTATION)
        rates = self.firing_rate(required_rates)
        osi = firing_rates_to_OSI(
            rates,
            terms.FIRING_RATE,
            terms.STIM_ORIENTATION,
            terms.ORIENTATION_SELECTIVITY,
            pool_cols=[terms.TRIAL_ID],
        )
        # this step removed the stimulus orientations, so we need to add them back
        common_columns = [c for c in parameters if c in osi]
        out = osi.set_index(common_columns)
        # pylint: disable=E1137
        out[terms.STIM_ORIENTATION] = parameters.set_index(common_columns)[terms.STIM_ORIENTATION]
        return out.reset_index()


for methname in BBPCircuit.__dict__:
    meth = getattr(BBPCircuit, methname)
    if hasattr(meth, "__doc__") and meth.__doc__ is not None:
        docstr = meth.__doc__
        MODIFIED = False
        if "{PARAMETER_DOCSTRING}" in docstr:
            docstr = docstr.format(PARAMETER_DOCSTRING=PARAMETER_DOCSTRING)
            MODIFIED = True
        if "{CONN_PARAMETER_DOCSTRING}" in docstr:
            docstr = docstr.format(CONN_PARAMETER_DOCSTRING=CONN_PARAMETER_DOCSTRING)
            MODIFIED = True
        if "{SIM_PARAMS_DOCSTRING}" in docstr:
            docstr = docstr.format(SIM_PARAMS_DOCSTRING=SIM_PARAMS_DOCSTRING)
            MODIFIED = True
        if MODIFIED:
            meth.__doc__ = docstr
