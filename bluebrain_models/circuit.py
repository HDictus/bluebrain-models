"""Methods for models of brain circuits."""
import warnings
from pathlib import Path
from typing import Iterable, Tuple
from multiprocessing import Pool
# pylint: disable=unused-import
import bluepysnap as bp
from bluepysnap.bbp import Cell
import numpy as np
import pandas as pd
import json
from analysis_neuro import terms, measurements
from analysis_neuro.exceptions import Assumption
from lazy import lazy
from tqdm import tqdm
from bluebrain_models.features import firing_rates_to_OSI # TODO: not this
from bluebrain_models.atlas import BBPAtlas
from bluebrain_models.cells import CellFilter, CELL_PARAMETERS
from bluebrain_models.cell_pairs import CellPairFilter, PAIR_PARAMS
from bluebrain_models.synapses import SynapseFilter
from bluebrain_models.simulations import SimFilter, SIM_PARAMS
from bluebrain_models.nest_simulations import NestSimulations
from bluebrain_models.snap_utils import concat_populations
from bluebrain_models.parameter_utils import pre_post_params
from bluebrain_models import soma_current
from analysis_neuro import features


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
    try:
        arr1, arr2 = activity_df.loc[pre], activity_df.loc[post]
    except KeyError:
        return np.nan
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
        simulator="NEURON",
        simulation_analysis_configs=None,
        use_target=None,
        shuffle=False,
        num_trials=1,
    ):
        """Initialize from a path to config.json."""
        self.nest_dir = None
        self._num_trials = num_trials
        self._simulation_analysis = simulation_analysis_configs
        self.config_path = Path(config_path)
        if self.config_path.is_dir():
            self._circuit = NestCirc(self.config_path)
            self.config_path = self.config_path / 'config.json'
            self.nest_dir = Path(config_path)
        else:
            self._circuit = bp.Circuit(self.config_path)

        self.label = label
        self._stand_in_regions = stand_in_regions
        self._use_target = use_target
        assert simulator in ("NEURON", "NEST")
        self.simulator = simulator
        if simulator == 'NEST' and not Path(config_path).is_dir(): # TODO: Messy
            self.nest_dir = self.config_path.parent
        self.shuffle = shuffle

    @lazy
    def atlas(self):
        """Atlas associated with this circuit."""
        atlas_path  = self._atlas_path
        if atlas_path is not None:
            return BBPAtlas(atlas_path)
            # unable to find specific atlas for circuit, assume is O1
        warnings.warn("No atlas found: assuming O1 geometry", Warning)
        return None

    @lazy
    def _atlas_path(self):
        if self.config_path.exists():
            config = json.loads(self.config_path.read_text())
            if "atlas" in config:
                path = _resolve_path(config['atlas'], config['manifest'], self.config_path)
                return path
        if (self.config_path.parent / '.atlas').exists():
            return self.config_path.parent / '.atlas'
        # TODO: not necessary
        ccpath = Path(self.config_path).parent / "CircuitConfig"
        if not ccpath.exists():
            ccpath = ccpath.parent.parent / "CircuitConfig"
        if ccpath.exists():
            with open(ccpath, "r", encoding="utf8") as confile:
                for line in confile.readlines():
                    line = line.strip()
                    if line.startswith("Atlas "):
                        path = line.split("Atlas ")[1].strip()
                        return path

        if (Path(self.config_path).parent.parent / ".atlas").exists():
            return Path(self.config_path).parent.parent / ".atlas"

    @lazy
    def _lgn_path(self):
        """Path to lgn model."""
        if self.simulator == 'NEURON':
            path = Path(json.loads(self.config_path.read_text())['lgn_model'].replace("$BASE_DIR", str(self.config_path.parent)))
        else:
            path = self.nest_dir / 'lgn'
        print("Using LGN", path)
        return path

    @lazy
    def cells(self) -> CellFilter:
        """Get cell ids based on parameters."""
        return CellFilter(self, self._circuit)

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
        if self.simulator == "NEURON":
            return SimFilter(self, self._simulation_analysis, shuffle=self.shuffle)
        return NestSimulations(self.nest_dir, circuit_model=self, shuffle=self.shuffle, num_trials=self._num_trials)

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

    def somatic_current(self, parameters):
        return soma_current.measure_soma_current(self, parameters)

    @lazy
    def _appended_hemisphere(self):
        # TODPO: since this has been rendered irrelevant, remove code that uses it, and remove it
        return False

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



    # TODO: public method?
    def _num_conns(self, params: pd.Series):
        conns = self.synapses.connections(params)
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
            # TODO: allow sampling to work across multiple measurement types
            #sampled_idx = np.random.choice(np.arange(len(pairs)), size=1500, replace=False)
            #sample = [pairs[i] for i in sampled_idx]
            sample = pairs

            gidsonly = [(pre[1], post[1]) for pre, post in sample]
            ind = pd.MultiIndex.from_tuples(gidsonly, names=[
                terms.PRESYNAPTIC + terms.CELL_ID,
                terms.POSTSYNAPTIC + terms.CELL_ID])

            rcorr = self._rcorr_for_pairs(ind)
            df = pd.DataFrame(
                {terms.RESPONSE_CORRELATION: rcorr,
                 **row}, index=rcorr.index)
            out.append(df)

        return pd.concat(out)

    @lazy
    def _rfs(self):
        # TODO: we should create a separate object for each measurement
        path = self.config_path.parent / "receptive_fields_blurred_5_degrees.parquet"
        return pd.read_parquet(path)

    def _rcorr_for_pairs(self, sample_idx):
        # TODO: should go through firing rate for gids or something
        # TODO: should be tested in isolation
        if not hasattr(self, "_rcorr_cache"):
            self._rcorr_cache = pd.Series(
                [], dtype=np.float32,
                index=pd.MultiIndex.from_tuples([], names=['sgid', 'tgid']))
        cached = self._rcorr_cache[self._rcorr_cache.index.intersection(sample_idx)]
        uncached_idx = sample_idx.difference(cached.index)
        if len(uncached_idx) == 0:
            return cached

        #spikes = self.simulations.spikes('natural-images', include_sim_data=False)
        #spikes = spikes.etl.q({'gid': [g for s, t in uncached_idx.values for g in (s, t)]})
        # TODO: with pop
        #rates = spikes.groupby(['gid', 'simulation_id', 'window'])['time'].count().sort_index()
        #rates = rates.set_index(['neuron_class', 'gid', 'simulation_id', 'window'])['mean_firing_rates_per_second'].sort_index()
        warnings.warn(
            "Assuming receptive field correlation explains response correlation.",
            Assumption
        )
        rates = self._rfs.transpose()
        pair_activities = (
            (rates, pre, post) for pre, post in uncached_idx.values)
        # TODO: use a manager to cache values OR change the way cell pairs works
        npairs = len(uncached_idx)

        rcorr = list(tqdm(map(_corr_tuple, pair_activities), total=len(uncached_idx)))#[r for r in tqdm(Pool().imap(_corr_tuple, pair_activities, chunksize=npairs//100), total=npairs)]
        self._rcorr_cache = pd.concat([self._rcorr_cache, pd.Series(rcorr, index=uncached_idx)])
        return self._rcorr_cache[sample_idx]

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
        syns = self.synapses(
            {
                terms.PRESYNAPTIC + terms.REGION: 'LGd',
                terms.POSTSYNAPTIC + terms.REGION: 'VISp'
            }, 
            properties=['@source_node', '@target_node']
        ).reset_index()
        tgids = syns['@target_node'].unique()

        for _, row in tqdm(parameters.iterrows(), total=len(parameters)):
            __, post_params = pre_post_params(row)
            # TODO: this 'edge effect avoidance' should be more central
            post_cells = self.cells({**post_params, terms.COLUMN_RADIUS: 150})
            #connections = self.synapses.connections(row)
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
        conns = self.synapses(row, properties=['conductance']).reset_index()
        if len(conns) == 0:
            return conns
        return conns.groupby(
            ['@target_node', '@source_node'])['conductance'].sum()

    def total_excitation(self, parameters):
        """Total excitatory connection strength from pre population to post cells."""
        # TODO: reuse code between this and innervation probability
        # TODO: we have a problem: you want to use two different methods
        #   in two different circumstances...
        assert (parameters[terms.PRESYNAPTIC + terms.REGION] == 'LGd').all(),\
            "Sorry, I broke it to make it faster for my usecase. Don't let me forget to fix it!"
        """
        cells = self.cells({terms.COLUMN_RADIUS: 150, terms.REGION: 'VISp'})
        precells = self.cells({terms.REGION: "LGd"})
        # we simulate only a small subset
        self.simulations.create_subset(cells + precells, "VISp_150um")
        for i, row in tqdm(parameters.iterrows()):
            # we use only one stimulus condition, as mean current is the same across
            # them in Lien and Scanziani 2013
            # we use only one trial, for efficiency reasons
            paths = self.simulations(
                row[terms.STIMULUS].df.iloc[:1],
                voltage_clamp=-70, subset="VISp_150um",
                ntrials=1
            )
            pre, post = pre_post_params(row)
            post_cells = self.cells({**post_params, terms.COLUMN_RADIUS: 150})
        """
        # TODO: general method for getting synpop
        # This is in part faster because we know that the pre cells
        #   will always be the same.
        #   need to come up with better approach
        # e.g. get pre groups, get post groups, get all syns in relevant pops
        #   then per pre group index syns and groupby post group
        syns = self.synapses(
            {
                terms.PRESYNAPTIC + terms.REGION: 'LGd',
                terms.POSTSYNAPTIC + terms.REGION: 'VISp'
            }, 
            properties=['@source_node', '@target_node', 'conductance']
        ).reset_index()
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
        return pd.concat(out).set_index(terms.CELL_ID)

    def relative_excitation(self, parameters):
        total = self.total_excitation(parameters)
        relative = total.drop(columns=[terms.TOTAL_EXCITATION])
        normby = total.etl.q({terms.POSTSYNAPTIC + terms.LAYER: 'L4', terms.POSTSYNAPTIC + terms.SYNAPSE_CLASS: 'EXC'})[terms.TOTAL_EXCITATION].mean()
        relative[terms.RELATIVE_EXCITATION] = total[terms.TOTAL_EXCITATION] / normby
        return relative

    def fraction_excitation_per_connection(self, parameters):
        out = []
        assert (parameters[terms.PRESYNAPTIC + terms.REGION] == 'LGd').all(),\
            "Sorry, I broke it to make it faster for my usecase. Don't let me forget to fix it!"
        syns = self.synapses(
            {
                terms.PRESYNAPTIC + terms.REGION: 'LGd',
                terms.POSTSYNAPTIC + terms.REGION: 'VISp'
            }, 
            properties=['@source_node', '@target_node', 'conductance']
        ).reset_index()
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
        if terms.COLUMN_RADIUS not in parameters:
            parameters[terms.COLUMN_RADIUS] = self.cells.RADIUS_NO_EDGE_EFFECTS
        for _, row in tqdm(parameters.iterrows(), total=len(parameters)):
            if row[terms.COLUMN_RADIUS] < self.cells.RADIUS_NO_EDGE_EFFECTS:
                num_columns = int(np.ceil(
                    self.cells._columns_sample_area / 
                    (np.pi * row[terms.COLUMN_RADIUS]**2)
                ))
                sstot = 0
                cptot = 0
                # TODO: this should be moved somewhere else
                #  somewhere it can be used to repeat column queries 
                #  for any measurement
                for colnum in range(num_columns):
                    params = pd.Series({
                        'column_num': colnum,
                        **row
                    })
                    cp, ss = self._get_connprob_and_ssize(params)
                    cptot += cp * ss
                    sstot += ss
                if sstot == 0:
                    connprob.append(np.nan)
                else:
                    connprob.append(cptot / sstot)
                sample_sizes.append(sstot)
            else:
                cp, ss = self._get_connprob_and_ssize(row)
                connprob.append(cp)
                sample_sizes.append(ss)

        return parameters.assign(
            **{terms.CONNECTION_PROBABILITY: connprob, terms.SAMPLE_SIZE: sample_sizes}
        )

    def _get_connprob_and_ssize(self, row):
        num_pairs = self._num_pairs(row)
        connections = self.synapses.connections(row)
        if num_pairs == 0:
            return np.nan, num_pairs
        return len(connections) / num_pairs, num_pairs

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
            connections = self.synapses.connections(params)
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
        for i, row in tqdm(parameters.iterrows(), total=len(parameters)):
            print("retrieving synapses")
            synapses = self.synapses(row, properties=['conductance'])
            print("combining conductances")
            conductances = synapses.groupby(
                ['@source_node', '@target_node'])['conductance'].sum()
            if row[terms.INCLUDE_UNCONNECTED]:
                print("inserting unconnected")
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

    @lazy
    def _distances_cache(self):
        return {}

    def _get_intersomatic_distance(
        self, cell_id_pairs: Iterable[Tuple[bp.utils.CircuitNodeId, bp.utils.CircuitNodeId]],
        position_func=None
    ):
        if position_func is None:
            position_func = self._cell_positions
        # TODO: cache values somehow
        #precells = list(set(cell_id for cell_id, _ in cell_id_pairs))
        #postcells = list(set(cell_id for _, cell_id in cell_id_pairs))
        if position_func not in self._distances_cache:
            self._distances_cache[position_func] = pd.Series(
                [], dtype=np.float32,
                index=pd.MultiIndex.from_tuples([], names=['sgid', 'tgid']))
        gidsonly = [(pre[1], post[1]) for pre, post in cell_id_pairs]
        ind = pd.MultiIndex.from_tuples(gidsonly, names=[
            terms.PRESYNAPTIC + terms.CELL_ID,
            terms.POSTSYNAPTIC + terms.CELL_ID])
        not_already_measured = ind.difference(self._distances_cache[position_func].index)
        # TODO: ew
        if len(not_already_measured) == 0:
            precells = np.unique(not_already_measured.get_level_values(0))
            postcells = np.unique(not_already_measured.get_level_values(1))
            pre_positions = position_func([('VISp_neurons', id_) for id_ in precells])
            post_positions = position_func([('VISp_neurons', id_) for id_ in postcells])
            distances = np.linalg.norm(
                pre_positions.values[..., np.newaxis, :] - post_positions.values[np.newaxis], axis=-1
            )
            distances = pd.DataFrame(
                distances, 
                index=pd.Series(precells, name='pre'),
                columns=pd.Series(postcells, name='post')
            )

            distances = distances.melt(ignore_index=False).reset_index().set_index(['pre', 'post'])['value']
            #pre_indices = {cell_id: index for index, cell_id in enumerate(pre_positions.axes[0])}
            #post_indices = {cell_id: index for index, cell_id in enumerate(post_positions.axes[0])}
            #index = ([pre_indices[pre] for pre, _ in cell_id_pairs],
            #         [post_indices[post] for _, post in cell_id_pairs])
            distances_inverse = pd.Series(distances.values, index=distances.index.swaplevel())
            distances_inverse = distances_inverse[distances_inverse.index.difference(distances.index)]
            self._distances_cache[position_func] = pd.concat([
                self._distances_cache[position_func],
                distances,
                distances_inverse]
            )
        index = pd.MultiIndex.from_tuples(gidsonly)
        return self._distances_cache[position_func].values#distances[index]

    def _get_horizontal_distance(self, cell_id_pairs):
        return self._get_intersomatic_distance(
            cell_id_pairs,
            position_func = self.get_flat_positions
            )

    @lazy
    def _flatmap(self):
        return self.atlas._atlas.load_data("mouse_isocortex_enhanced/flatmap_both_downsampled")

    def get_flat_positions(self, precells):
        # From Sirio's preprint
        flatmap_um_ratio = 3570
        prp = self._cell_positions(precells)
        pre_positions = pd.DataFrame(self._flatmap.lookup(prp.values), columns=['x', 'z'], index=prp.index) * flatmap_um_ratio
        return pre_positions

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
            pre, post = zip(*pairs)
            df = pd.DataFrame({
                **params, **{
                    terms.INTERSOMATIC_DISTANCE: distances,
                    terms.PRESYNAPTIC + terms.CELL_ID: [p[1] for p in pre],
                    terms.POSTSYNAPTIC + terms.CELL_ID: [p[1] for p in post]
                    }}).set_index([terms.PRESYNAPTIC + terms.CELL_ID, terms.POSTSYNAPTIC + terms.CELL_ID])
            frames.append(df)
        return pd.concat(frames)

    def current_fm_amplitude(self, parameters):
        parameters = parameters.copy()
        parameters[terms.COLUMN_RADIUS] = 100
        currents = soma_current.soma_current(self, parameters)
        out = []
        for row, row_currents in currents:
            #row_currents = row_currents.etl.q({**row})
            for (tgid, ori), currs in row_currents.groupby([
                    terms.CELL_ID, terms.STIM_ORIENTATION
                ]):
                fmod = features.frequency_modulation_amplitude(currs['time'], currs[terms.SOMATIC_CURRENT], currs[terms.TEMPORAL_FREQUENCY].iloc[0])
                out.append({
                    terms.CELL_ID: tgid,
                    terms.CURRENT_FM_AMPLITUDE: fmod,
                    terms.STIM_ORIENTATION: ori,
                    **row})
        return pd.DataFrame(out)

    def osi_current_fm(self, parameters):
        fm_amp = self.current_fm_amplitude(parameters)
        osi = features.g_OSI_signal(
            fm_amp[terms.CURRENT_FM_AMPLITUDE],
            fm_amp[terms.STIM_ORIENTATION],
            fm_amp[terms.CELL_ID])

        return pd.DataFrame({
            terms.OSI_CURRENT_FM: osi.values,
            terms.CELL_ID: osi.index,
            **parameters.iloc[0]})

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
        
    # TODO: elegantly combine OSI and firing rate functions
    # TODO: doesn't play nice with column sims
    def firing_rate(self, parameters):
        rates = self.simulations.firing_rate(parameters, num_trials=4)
        out_rates = []
        for i, params in parameters.iterrows():
            if terms.REGION not in params or params[terms.REGION] == 'VISp':
                params[terms.COLUMN_RADIUS] = 300
            cells = [tuple(id_) for id_ in self.cells(params)]
            #if len(cells) > 0: 
                #import pdb; pdb.set_trace()
            rates_for_cells = rates.etl.q({
                terms.CELL_ID: cells}
            )
            #out_rates.append(rates_for_cells.assign(**params))
            missing = pd.DataFrame({
                terms.CELL_ID: cells,
                terms.FIRING_RATE: 0
            }).assign(**params).set_index(terms.CELL_ID)
            missing[terms.FIRING_RATE] = rates_for_cells.groupby(terms.CELL_ID)[terms.FIRING_RATE].mean()
            out_rates.append(missing.fillna(0).reset_index())
        return pd.concat(out_rates)

    def orientation_selectivity(self, parameters: pd.DataFrame):
        """Measure the orientation selectivity index of cells wrt. a stimulus.

        {SIM_PARAMS_DOCSTRING}

        for orientation selectivity, stimulus orientation must be tuples indicating
        the orientations compared to establish selectivity.
        """
        return self.simulations.orientation_selectivity(parameters)

    @lazy
    def _cortex_rf_properties(self):
        return pd.read_csv(self._lgn_path / "cortex-rfs.csv")
    
    def _pref_orientation_for_cells(self, cell_ids):
        return self._cortex_rf_properties['Preferred stimulus direction (degrees)'].reindex(cell_ids, fill_value=np.nan)


def _resolve_path(path, manifest, config_path):
    return path.replace('$BASE_DIR', str(config_path.parent))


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

