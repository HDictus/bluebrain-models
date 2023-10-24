"""Methods for models of brain circuits."""
import warnings
from pathlib import Path
from typing import Iterable, Tuple
# pylint: disable=unused-import
import blueetl
import bluepysnap as bp
import numpy as np
import pandas as pd
import tqdm
from analysis_neuro import terms
from lazy import lazy
from bluebrain_models.features import firing_rates_to_OSI
from bluebrain_models.atlas import BBPAtlas
from bluebrain_models.cells import CellFilter, CELL_PARAMETERS
from bluebrain_models.cell_pairs import CellPairFilter
from bluebrain_models.synapses import SynapseFilter
from bluebrain_models.simulations import SimFilter, SIM_PARAMS
from bluebrain_models.snap_utils import concat_populations
from bluebrain_models.parameter_utils import pre_post_params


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

    SUPPORTED_PARAMS = SUPPORTED_PARAMS

    # pylint: disable=too-many-arguments
    def __init__(
        self,
        config_path,
        label="model",
        use_campaign=None,
        stand_in_regions=None,
        use_target=None,
    ):
        """Initialize from a path to config.json."""
        self._circuit = bp.Circuit(config_path)
        self.config_path = config_path
        self.label = label
        self._stand_in_regions = stand_in_regions
        self._use_target = use_target
        if use_campaign is not None:
            self._use_campaign(use_campaign, use_target)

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

    @lazy
    def cells(self):
        """Get cell ids based on parameters."""
        return CellFilter(self, self._use_target)

    @lazy
    def pairs(self):
        """Get pairs of cell ids based on parameters."""
        return CellPairFilter(self)

    @lazy
    def synapses(self):
        """Get synapses based on parameters."""
        return SynapseFilter(self)

    @lazy
    def simulations(self):
        """Get simulations matching parameters."""
        return SimFilter(self)

    def mtype(self, params=None):
        """Get the mtypes of cells satisfying parameters."""
        if params is None:
            grp = concat_populations(
                self._circuit.nodes.get(properties=["mtype"]))
            return pd.DataFrame({terms.MTYPE: grp["mtype"].values})

        ids = self.cell_ids(params)
        grp = concat_populations(
            self._circuit.nodes.get(
                bp.circuit_ids.CircuitNodeIds.from_tuples(list(ids[terms.CELL_ID])),
                properties=["mtype"]))
        return ids[params.columns].assign(**{terms.MTYPE: grp["mtype"].values})

    def _use_campaign(self, path: str, target: str = "Mosaic"):
        """Make this model exclusively use the provided simulation campaign."""
        self.simulations.use_campaign(path, target)

    @lazy
    def _appended_hemisphere(self):
        example = next(self._circuit.nodes.get(1, properties=["region"]))[1].iloc[0, 0]
        return "@left" in example or "@right" in example

    @lazy
    def _hemispheres(self):
        all_hemis = concat_populations(self._circuit.nodes.get(properties=["hemisphere"]))
        return all_hemis["hemisphere"].unique()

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
            currids = self.cells(row)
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

    def _num_pairs(self, params: pd.Series):
        if len(self.pairs.select_filters(params)) > 0:
            return len(self.pairs(params))

        pre, post = pre_post_params(params)
        return len(self.cells(pre)) * len(self.cells(post))

    def _connections(self, params: pd.Series):
        synapses = self.synapses(params)
        return synapses.reset_index().groupby(
            ['@source_node', '@target_node'])['edge_ids'].count()

    def _num_conns(self, params: pd.Series):
        conns = self._connections(params)
        return len(conns)

    def fraction_innervated(self, parameters: pd.DataFrame):
        """Return the fraction of the post cells innervated by pre.

        parameters describe the pre and post synaptic cell populations to measure
        the fraction innervated for.
        {CONN_PARAMETER_DOCSTRING}
        """
        out = []
        for _, row in tqdm.tqdm(parameters.iterrows(), total=len(parameters)):
            __, post_params = pre_post_params(row)
            post_cells = self.cells(post_params)
            connections = self._connections(row)
            if len({post[0] for post in post_cells}) > 1:
                raise NotImplementedError(
                    "For the time being we assume that a given connectivity measurement"
                    " involves only one pre and one post population. Looks like this assumption"
                    " is not true for your usecase. Please make a pull request"
                )
            innervated_cells = connections.reset_index()['@target_node'].unique()
            out.append(len(innervated_cells) / len(post_cells))
        return parameters.assign(**{
            terms.FRACTION_INNERVATED: out
        })

    def fraction_excitation_per_connection(self, parameters):
        # TODO: should use conductance, ideally conductance measurement method
        out = []
        for _, row in parameters.iterrows():
            conns = self._connections(row)
            fraction = conns / conns.reset_index().groupby('@target_node')[conns.name].sum()
            out.append(
                pd.DataFrame(
                    {**row,
                     terms.FRACTION_EXCITATION_PER_CONNECTION: fraction.values}
                )
            )
        (print(out))
        return pd.concat(out)
        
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
        return concat_populations(self._circuit.nodes.get(
            bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in ids]),
            properties=["x", "y", "z"]))

    def _get_intersomatic_distance(
        self, cell_id_pairs: Iterable[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]]
    ):
        precells = list(set(cell_id for cell_id, _ in cell_id_pairs))
        postcells = list(set(cell_id for _, cell_id in cell_id_pairs))

        pre_positions = self._cell_positions(precells)
        post_positions = self._cell_positions(postcells)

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
            pairs = self.pairs(params)
            distances = self._get_intersomatic_distance(pairs)
            frames.append(pd.DataFrame({**params, **{terms.INTERSOMATIC_DISTANCE: distances}}))
        return pd.concat(frames)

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
            return dataframe.etl.q(
                {
                    "simulation_id": sim_ids,
                    "gid": [id_[1] for id_ in cell_ids],
                }
            ).reset_index()

        with self.simulations.create_analyzer(parameters) as analyzer:
            frames = []
            for _, params in tqdm.tqdm(parameters.iterrows(), total=parameters.shape[0]):
                simids = self.simulations(params, analyzer)
                cellids = self.cells(params)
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
