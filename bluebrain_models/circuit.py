"""Methods for models of brain circuits."""
import warnings
from pathlib import Path
from typing import Iterable, Tuple
from multiprocessing import Pool
# pylint: disable=unused-import
import blueetl
import bluepysnap as bp
from bluepysnap.bbp import Cell
import numpy as np
import pandas as pd
import json
from analysis_neuro import terms, measurements
from analysis_neuro.exceptions import Assumption
from lazy import lazy
from tqdm import tqdm
import pingouin
from vision_analyses import terms as vissim
from bluebrain_models.features import firing_rates_to_OSI
from bluebrain_models.atlas import BBPAtlas
from bluebrain_models.cells import CellFilter, CELL_PARAMETERS
from bluebrain_models.cell_pairs import CellPairFilter, PAIR_PARAMS
from bluebrain_models.synapses import SynapseFilter
from bluebrain_models.simulations import SimFilter, SIM_PARAMS
from bluebrain_models.snap_utils import concat_populations
from bluebrain_models.parameter_utils import pre_post_params


SUPPORTED_PARAMS = {**CELL_PARAMETERS, **SIM_PARAMS, **PAIR_PARAMS}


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

_PSP_CONDUCTANCE_RATIO = 1 # ratio used to estimate psp amplitude from conductance

def _corr_tuple(tuple_args):
    activity_df, pre, post = tuple_args
    arr1, arr2 = activity_df.loc[pre], activity_df.loc[post]
    return np.corrcoef(arr1, arr2)[0, 1]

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
        stand_in_regions=None,
        simulation_analysis_configs=None,
        use_target=None,
    ):
        """Initialize from a path to config.json."""
        self._simulation_analysis = simulation_analysis_configs
        self._circuit = bp.Circuit(config_path)
        self.config_path = Path(config_path)
        self.label = label
        self._stand_in_regions = stand_in_regions
        self._use_target = use_target

    @lazy
    def atlas(self):
        """Atlas associated with this circuit.

        Atlas access via the bluepysnap circuit is coming
        Until then, assume we can use the latest ccfv3 atlas for geometric data
        """
        config = json.loads(Path(self.config_path).read_text())
        if "atlas" in config:
            return BBPAtlas(config["atlas"])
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
    def cells(self) -> CellFilter:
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
        return SimFilter(self, self._simulation_analysis)

    def mtype(self, params=None):
        """Get the mtypes of cells satisfying parameters."""
        if params is None:
            grp = concat_populations(
                self._circuit.nodes.get,
                properties=[Cell.MTYPE]
            )
            return grp.rename(columns={Cell.MTYPE: terms.MTYPE}).reset_index(drop=True)

        ids = self.cell_ids(params)
        grp = concat_populations(
            self._circuit.nodes.get,
            bp.circuit_ids.CircuitNodeIds.from_tuples(list(ids[terms.CELL_ID])),
            properties=[Cell.MTYPE]
        )
        return ids[params.columns].assign(**{terms.MTYPE: grp[Cell.MTYPE].values})

    @lazy
    def _appended_hemisphere(self):
        example = next(self._circuit.nodes.get(1, properties=[Cell.REGION]))[1].iloc[0, 0]
        return "@left" in example or "@right" in example

    @lazy
    def _hemispheres(self):
        all_hemis = concat_populations(
            self._circuit.nodes.get,
            properties=['hemisphere']
        )
        return all_hemis['hemisphere'].unique()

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

    # TODO: public method?
    def _num_conns(self, params: pd.Series):
        conns = self._connections(params)
        return len(conns)
    
    # TODO: this should be moved to analysis_neuro as a standalone function
    #  we will need to ensure that the interface for FIRING_RATE
    #  is sufficiently well specified.
    #  we will probably need a term like terms.STIMULUS_ID for use with rcorr or sth
    #  In any case, to design it well we will need to create a meaningful experiment representation
    #  I wonder how this will go wrt implementing a DSL?
    #  we can use a method with a set of procedural invocations (that can be overwritten by the modeler)
    #  to provide more context to the experimental parameterization
    def response_correlation(self, parameters: pd.DataFrame):
        """Return the pearson correlation of pairs of neurons.
        
        The parameters describe the neuron types to measure and the simulation conditions.
        Cell and connectivity parameters:
        {CONN_PARAMETER_DOCSTRING}
        Additionally, simulation parameters:
        {SIM_PARAMS_DESCRIPTION}
        """
        out = []
        for i, row in parameters.iterrows():
            # TODO: should we use pairs or not?
            pairs = self.pairs(row)
            # TODO: parameterize ssize
            sampled_idx = np.random.choice(np.arange(len(pairs)), size=1500, replace=False)
            sample = [pairs[i] for i in sampled_idx]
            #sample = pairs
            rcorr = self._rcorr_for_pairs(sample)
            gidsonly = [(pre[1], post[1]) for pre, post in sample]
            ind = pd.MultiIndex.from_tuples(gidsonly, names=[
                terms.PRESYNAPTIC + terms.CELL_ID,
                terms.POSTSYNAPTIC + terms.CELL_ID])
            df = pd.DataFrame(
                {terms.RESPONSE_CORRELATION: rcorr,
                 **row}, index=ind)
            out.append(df)

        return pd.concat(out)

    def _rcorr_for_pairs(self, sample):
        # TODO: should go through firing rate for gids or something
        # TODO: should be tested in isolation
        with self.simulations.natural_images as ana:
            rates = ana.spikes.features.by_gid.df.reset_index()
        rates = rates.set_index(['neuron_class', 'gid', 'simulation_id', 'window'])['mean_firing_rates_per_second'].sort_index()

        pair_activities = (
            (rates, pre, post) for pre, post in sample)
        # TODO: use a manager to cache values OR change the way cell pairs works
        npairs = len(sample)
        rcorr = [r for r in tqdm(Pool().imap(_corr_tuple, pair_activities, chunksize=npairs//100), total=npairs)]
        
        return np.array(rcorr)                       

    def fraction_innervated(self, parameters: pd.DataFrame):
        """Return the fraction of the post cells innervated by pre.

        parameters describe the pre and post synaptic cell populations to measure
        the fraction innervated for.
        {CONN_PARAMETER_DOCSTRING}
        """
        out = []
        nsamples = []
        assert (parameters[terms.PRESYNAPTIC + terms.REGION] == 'LGd').all(),\
            "Sorry, I broke it to make it faster for my usecase. Don't let me forget to fix it!"
        # TODO: general method for getting synpop
        # This is in part faster because we know that the pre cells
        #   will always be the same.
        #   need to come up with better approach
        # e.g. get pre groups, get post groups, get all syns in relevant pops
        #   then per pre group index syns and groupby post group
        edges = self._circuit.edges['LGd_neurons__VISp_neurons__chemical_synapse']
        syns = edges.get(edges.ids(), properties=['@source_node', '@target_node'])
        tgids = syns['@target_node'].unique()
        for _, row in tqdm(parameters.iterrows(), total=len(parameters)):
            __, post_params = pre_post_params(row)
            # TODO: this 'edge effect avoidance' should be more central
            post_cells = self.cells({**post_params, terms.COLUMN_RADIUS: 150})
            #connections = self._connections(row)
            if len({post[0] for post in post_cells}) > 1:
                raise NotImplementedError(
                    "For the time being we assume that a given connectivity measurement"
                    " involves only one pre and one post population. Looks like this assumption"
                    " is not true for your usecase. Please make a pull request"
                )
            #innervated_cells = connections.reset_index()['@target_node'].unique()
            ninnervated = np.isin([p[1] for p in post_cells], tgids).sum()
            out.append(ninnervated / len(post_cells))
            nsamples.append(len(post_cells))
        return parameters.assign(**{
            terms.FRACTION_INNERVATED: out,
            terms.SAMPLE_SIZE: nsamples
        })


    def _connection_strengths(self, row):
        warnings.warn(
            "Assuming the contribution of each connection to total post-synaptic current is proportional to"
            " the synaptic conductance",
        Assumption)
        return self.synapses(row, properties=['conductance']).reset_index().groupby(
            ['@target_node', '@source_node'])['conductance'].sum()

    def total_excitation(self, parameters):
        """Total excitatory connection strength from pre population to post cells."""
        # TODO: reuse code between this and innervation probability
        assert (parameters[terms.PRESYNAPTIC + terms.REGION] == 'LGd').all(),\
            "Sorry, I broke it to make it faster for my usecase. Don't let me forget to fix it!"
        # TODO: general method for getting synpop
        # This is in part faster because we know that the pre cells
        #   will always be the same.
        #   need to come up with better approach
        # e.g. get pre groups, get post groups, get all syns in relevant pops
        #   then per pre group index syns and groupby post group
        edges = self._circuit.edges['LGd_neurons__VISp_neurons__chemical_synapse']
        syns = edges.get(edges.ids(), properties=['@source_node', '@target_node', 'conductance'])
        strs = syns.groupby('@target_node')['conductance'].sum()
        out = []
        for i, row in tqdm(parameters.iterrows(), total=len(parameters)):
            __, post_params = pre_post_params(row)
            # TODO: this 'edge effect avoidance' should be more central
            post_cells = self.cells({**post_params, terms.COLUMN_RADIUS: 150})
            tots = strs[[p[1] for p in post_cells if p[1] in strs.index]]
            out.append(pd.DataFrame({
                **row,
                terms.CELL_ID: tots.index,
                terms.TOTAL_EXCITATION: tots.values}))
        return pd.concat(out)

    def relative_excitation(self, parameters):
        total = self.total_excitation(parameters)
        relative = total.drop(columns=[terms.TOTAL_EXCITATION])
        relative[terms.RELATIVE_EXCITATION] = total[terms.TOTAL_EXCITATION] / total[terms.TOTAL_EXCITATION].mean()
        return relative    
    
    def fraction_excitation_per_connection(self, parameters):
        out = []
        assert (parameters[terms.PRESYNAPTIC + terms.REGION] == 'LGd').all(),\
            "Sorry, I broke it to make it faster for my usecase. Don't let me forget to fix it!"
        edges = self._circuit.edges['LGd_neurons__VISp_neurons__chemical_synapse']
        syns = edges.get(edges.ids(), properties=['@source_node', '@target_node', 'conductance'])
        for _, row in tqdm(parameters.iterrows()):
            __, post_params = pre_post_params(row)
            post_cells = self.cells({terms.COLUMN_RADIUS: 100, **post_params})
            conns = syns[np.isin(syns['@target_node'], [p[1] for p in post_cells])]\
                .groupby(['@source_node', '@target_node'])['conductance'].sum()
            # TODO: some duplication with total_excitation
            #   any easy way to resolve that? for instance, caching _connection_strengths results?
            fraction = conns / conns.reset_index().groupby('@target_node')['conductance'].sum()
            out.append(
                pd.DataFrame(
                    {**row,
                     terms.FRACTION_EXCITATION_PER_CONNECTION: fraction.values}
                )
            )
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
        sample_sizes = []
        for _, row in parameters.iterrows():
            num_pairs = self._num_pairs(row)
            connections = self._connections(row)
            if num_pairs == 0:
                connprob.append(np.nan)
            else:
                connprob.append(len(connections) / num_pairs)
            sample_sizes.append(num_pairs)

        return parameters.assign(
            **{terms.CONNECTION_PROBABILITY: connprob, terms.SAMPLE_SIZE: sample_sizes}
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

    def psp_amplitude(self, parameters):
        """Return an estimate of psp amplitude based on total conductance.

        parameters describe the pathways to analyzer:
        {CONN_PARAMETER_DOCSTRING}

        Returns:
           a DataFrame of the same form as parameters with an added column for the
           psp amplitude
        """
        out = []
        # TODO: we can have psp calibration output a dataframe of PSP_CONDUCTANCE_RATIO for each pathway
        #   we could use that here to have some accuracy
        # TODO: alongside all the others, get whole connectome then index
        for i, row in parameters.iterrows():
            synapses = self.synapses(row, properties=['conductance'])
            conductances = synapses.reset_index().groupby(
                ['@source_node', '@target_node'])['conductance'].sum()
            if row[terms.INCLUDE_UNCONNECTED]:
                pairs = self.pairs(row)
                pair_gids = pd.MultiIndex.from_tuples(
                    [(pre[1], post[1]) for pre, post in pairs],
                    names=['@source_node', '@target_node'])
                conductances = pd.concat([
                    conductances,
                    pd.Series(0, index=pair_gids.difference(conductances.index))])

            pre = conductances.index.get_level_values(0)
            post = conductances.index.get_level_values(1)
            out.append(pd.DataFrame({
                terms.PSP_AMPLITUDE: conductances.values * _PSP_CONDUCTANCE_RATIO,
                terms.PRESYNAPTIC + terms.CELL_ID: pre,
                terms.POSTSYNAPTIC + terms.CELL_ID: post,
                **row}).set_index(
                    [terms.PRESYNAPTIC + terms.CELL_ID, terms.POSTSYNAPTIC + terms.CELL_ID]))
        return pd.concat(out)

    def _cell_positions(self, ids):
        return concat_populations(
            self._circuit.nodes.get,
            bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in ids]),
            properties=["x", "y", "z"]
        )

    def _get_intersomatic_distance(
        self, cell_id_pairs: Iterable[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]]
    ):
        # TODO: cache values somehow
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
        out = []
        for _, row in parameters.iterrows():
            cells = self.cells(row)
            activity = self.simulations(row).set_index(['population', 'gid'])
            cells_in = activity.index.intersection(cells)
            if len(cells_in) == 0:
                continue
            rates = activity.loc[cells_in, ['simulation_id', 'mean_firing_rates_per_second', 'window']]
            # TODO: tuples break stuff. We should use custom dtypes or intervals instead
            data_dict = {
                **row,
                terms.CELL_ID: [tuple(c) for c in rates.index],
                terms.TRIAL_ID: rates['simulation_id'].values,
                terms.FIRING_RATE: rates['mean_firing_rates_per_second'].values,
                # TODO: lmao stupid
                'stim_id': [(sid, stid) for sid, stid in zip(rates.simulation_id, rates.window)]}
            for k, v in data_dict.items():
                if isinstance(v, tuple):
                    data_dict[k] = [v for _ in data_dict[terms.FIRING_RATE]]
            out.append(pd.DataFrame(data_dict))
        return pd.concat(out).reset_index(drop=True)

    def orientation_selectivity(self, parameters: pd.DataFrame):
        """Measure the orientation selectivity index of cells wrt. a stimulus.

        {SIM_PARAMS_DOCSTRING}

        for orientation selectivity, stimulus orientation must be tuples indicating
        the orientations compared to establish selectivity.
        """
        # TODO: setup more isolated tests and benchmarks
        # TODO: use the method in analysis-neuro instead, wtf.
        # measure orientation selectivity based on firing rate
        def _calculate_osi(dataframe):
            rates = dataframe[terms.FIRING_RATE]
            orientations = dataframe[terms.STIM_ORIENTATION]
            return np.abs(np.sum(rates * np.exp(2 * 1j * np.deg2rad(orientations))) / np.sum(rates))
        # TODO: we can make firing rate more efficient like this too
        with self.simulations.drifting_gratings as analyzer:
            activity = analyzer.spikes.features.by_gid.df.reset_index()
            activity = activity.etl.q({"window": "stimulus"})
            sims = analyzer.spikes.repo.simulations.df
            self.simulations._add_attrs_to_df(analyzer, sims)

        parameterized_simulations = pd.DataFrame({
            'simulation_id': sims.simulation_id,
            terms.STIM_ORIENTATION: sims[vissim.ORIENTATION],
            terms.TEMPORAL_FREQUENCY: sims[vissim.DRIFT_SPEED] *sims[vissim.SPATIAL_FREQUENCY] * 1000,
            terms.SPATIAL_FREQUENCY: sims[vissim.SPATIAL_FREQUENCY],
        }).set_index('simulation_id')
        activity[parameterized_simulations.columns] = parameterized_simulations.loc[activity.simulation_id].values
        activity[terms.FIRING_RATE] = activity['mean_firing_rates_per_second']
        tf = activity.set_index(terms.TEMPORAL_FREQUENCY).groupby('gid')[terms.FIRING_RATE].idxmax()
        activity = activity.set_index([terms.CELL_ID, terms.TEMPORAL_FREQUENCY]).loc[list(tf.items())].reset_index()
        activity = activity.groupby(['neuron_class', 'gid', terms.STIM_ORIENTATION])[terms.FIRING_RATE].mean().reset_index()
        
        activity['scaled'] = activity[terms.FIRING_RATE] * np.exp(
            2 * 1j * np.deg2rad(activity[terms.STIM_ORIENTATION]))
        grp_by_gid = activity.groupby(['neuron_class', 'gid'])
        # TODO: this should be cached somewhere.
        #   can we build that caching into orientation_selectivity in analysis-neuro?
        #   maybe some sort of aspect-oriented solution?
        osi = (grp_by_gid['scaled'].sum() / grp_by_gid[terms.FIRING_RATE].sum()).abs()
        # TODO: handle case with overlapping population queries
        print(osi)
        out = []
        for i, params in parameters.iterrows():
            cell_ids = pd.MultiIndex.from_tuples(self.cells(params), names=['neuron_class', 'gid'])
            cells_osi = osi.loc[cell_ids.intersection(osi.index)]
            out.append(pd.DataFrame({
                terms.CELL_ID: [tuple(i) for i in cells_osi.index],
                terms.ORIENTATION_SELECTIVITY: cells_osi.values,
                **params}))
        return pd.concat(out)

    def _pref_orientation_for_cells(self, cell_ids):
        activity = self.simulations.drifting_gratings.spikes.features.by_gid.df.reset_index()
        activity = activity.etl.q({"window": "stimulus", 'gid': [id_[1] for id_ in cell_ids]})
        activity[terms.STIM_ORIENTATION] = self.simulations.drifting_gratings.spikes.repo.simulations.df.set_index('simulation_id').loc[activity['simulation_id'], vissim.ORIENTATION].values
        prefs = activity.set_index(terms.STIM_ORIENTATION).groupby(['neuron_class', 'gid'])['mean_firing_rates_per_second'].idxmax()
        return prefs.loc[cell_ids]


for methname in BBPCircuit.__dict__:
    meth = getattr(BBPCircuit, methname)
    if hasattr(meth, "__doc__") and meth.__doc__ is not None:
        docstr = meth.__doc__
        MODIFIED = False
        for documentation_constant in [
            PARAMETER_DOCSTRING,
            CONN_PARAMETER_DOCSTRING,
            SIM_PARAMS_DESCRIPTION,
            SIM_PARAMS_DOCSTRING
        ]:
            constant_id = '{' + f'documentation_constant.__name__' + '}'
            if constant_id in docstr:
                docstr = docstr.replace(constant_id, documentation_constant)
                MODIFIED = True

        if MODIFIED:
            meth.__doc__ = docstr
