
import pandas as pd
import numpy as np
import subprocess
import json
from pathlib import Path
from analysis_neuro import terms
from tqdm import tqdm
from bluebrain_models.subset import create_subset, choose_subset_dir

# TODO: refactor, this is very.... implementation-y?

# TODO: loading spikes in windows: only select appropriate window

GRAY_SCREEN_TIME = 500 # ms of gray screen before stimulus
STIM_TIME = 2500 # duration of stimulus in ms

class NestSimulations:
    
    SIMULATION_SCRIPTS_DIR = Path("/home/dictus/simulations")
    
    def __init__(self, nest_dir, circuit_model=None, shuffle=False):
        self.nest_dir = nest_dir
        self.circuit_model = circuit_model
        self.shuffle = shuffle
        return
    
    def __call__(self, parameters, num_trials=1):
        simulation_params =  parameters[terms.STIMULUS].df.assign(**parameters)
        return self.simulate(simulation_params, num_trials=num_trials) # TODO: cannot necessarily do this
        # TODO: could there be a better way to specify this?
        # this function would be better titled: measure thalamocortical input current
        
        #silenced_params = [col for col in parameters if col.startswith(terms.SILENCED)]
        #if len(silenced_params) != 1 or (parameters[terms.SILENCED + terms.REGION] != 'VISp').any():
        #    raise NotImplementedError(
        #        "When measuring voltage clamp at the moment we use all cells, which only makes sense if the cells in question are silenced."
        #        "This would not be appropriate for this experiment, so you will need to update the implementation."
        #    )
        # TODO: specifics that will not generalize. How do?
        #cells = model.cells({terms.COLUMN_RADIUS: 75, terms.REGION: 'VISp'})
        #cells += model.cells({terms.REGION: 'LGd'})

        #model.create_subset(cells, "TC_column", exclude_edgepops=('VISp', 'VISp'))
    
    def create_subset(self, cell_ids, name, exclude_edgepops=None):
        # TODO: I get the impression this should be its own object or module
        cellids = pd.DataFrame(cell_ids, columns=['pop', 'ids'])
        return create_subset(self.nest_dir, cellids, name)

    def simulate(self, stimuli: pd.DataFrame, subset=None, num_trials: int=1):
        """Select and run simulations corresponding to stimuli."""
        simulations_df = []
        for i, stimulus in stimuli.iterrows():
            if subset is not None:
                circuit_dir = choose_subset_dir(self.nest_dir, subset)
                if not circuit_dir.exists():
                    raise IOError(f"No subset named {subset} exists.")
                simpath = self.launch_simulation(stimulus, circuit_dir=circuit_dir)
                continue
            for trial_num in range(num_trials):
                simpath = self.launch_simulation(stimulus, circuit_dir=self.nest_dir, trial_num=trial_num)
                simulations_df.append({**stimulus, 'path': simpath})
        return pd.DataFrame(simulations_df)

    def launch_simulation(self, stimulus, circuit_dir=None, trial_num=0):
        sims_dir = circuit_dir / 'simulations'
        if terms.VOLTAGE_CLAMP in stimulus:
            if not _recorded_region_is_silenced(stimulus):
                raise NotImplementedError(
                    "Currently we apply the voltage clamp to all neurons in the recorded region. "
                    "This is only appropriate if the whole region is silenced in the experiment. "
                    "In this experiment the recorded region is not silenced, and therefore this is not appropriate. "
                )
            sims_dir = sims_dir / f'vclamp{stimulus[terms.VOLTAGE_CLAMP]}mV'
        lgn_dir = Path(self.nest_dir / 'lgn') # json.loads(self.config_path.read_text())['lgn_model]
        lgn_sims_dir = lgn_dir / 'simulations'
        lgn_sims_dir.mkdir(exist_ok=True)
        sims_dir.mkdir(exist_ok=True, parents=True)
        width, height = extract_dimensions(stimulus)
        simpath = choose_sim_path(
            sims_dir,
            stimulus, 
            width,
            height,
            trial_num
        )
        lgn_simpath = choose_sim_path(
            lgn_sims_dir,
            stimulus,
            width,
            height,
            trial_num
        )

        if (simpath / 'output_spikes.parquet').exists():
            return simpath

        simpath.mkdir(parents=True, exist_ok=True)
        script = self.SIMULATION_SCRIPTS_DIR / 'simulate.bash'
        launch(circuit_dir, script, simpath, lgn_simpath, stimulus, width, height)
        return simpath
    
    def read_soma_current(self, paths):
        out = []
        for i, pathdata in tqdm(paths.iterrows(), total=len(paths)):
            data = _read_parquet(pathdata['path'] / 'measurements.parquet')
            data = data[data['times'] > GRAY_SCREEN_TIME] # restrict to stimulus part of sim
            data['node_id'] = [(pop, nid) for pop, nid in data[['population', 'node_id']].values]
            for k, v in pathdata.items():
                if isinstance(v, tuple):
                    pathdata[k] = [v] * len(data)
            # experiments, at least lien and scanziani, attempt to cancel out holding current
            #  our current clamp measurement does not
            # so we neeed to re-calculate I, unfortunately
            # TODO: this is actually an argument in favor of measuring properties such as 
            #  pathway_current rather than soma current
            #  lien and scanziani, to measure the desired property, corrected several things out
            #  this would actuallly be easier if we hadn't so closely mimicked the experimental apparatus
            # negative current is depolarizing
            # pA -> nA

            data['I'] = ((0-data['V_m']) * data['g_1'] + (-85 - data['V_m']) * data['g_2']) / -1000 
            out.append(data[['node_id', 'I', 'times']].rename(
                columns={'node_id': terms.CELL_ID,
                         'times': 'time',
                         'I': terms.SOMATIC_CURRENT}).assign(**pathdata)
            )
        return pd.concat(out)

    def _spikes(self, simulations):
        allspikes = []
        for i, row in tqdm(simulations.iterrows(), total=len(simulations)):
            spikes = _read_parquet(row['path'] / 'output_spikes.parquet')
            out = pd.DataFrame({k: [v] * len(spikes) for k, v in row.items()})
            out[terms.CELL_ID] = [(pop, gid) for pop, gid in spikes[['population', 'node_ids']].values]
            out['timestamps'] = spikes['timestamps'].values
            allspikes.append(out)
        return pd.concat(allspikes)

    # TODO: need to seriously rethink this
    def spike_times(self, parameters, num_trials=1):
        allspikes = []
        for stim in parameters[terms.STIMULUS].unique():
            allspikes.append(
                self._spikes(
                    self({terms.STIMULUS: stim}, num_trials=num_trials)
                ))
        allspikes = pd.concat(allspikes)
        allspikes = allspikes[allspikes['timestamps'] > GRAY_SCREEN_TIME]
        return allspikes
        #out = []
        #for i, row in parameters.iterrows():
        #    cells = self.circuit_model.cells(row)
        #    out.append(allspikes.etl.q({terms.CELL_ID: cells}).assign(**row))
        #return pd.concat(out)

    def firing_rate(self, parameters, num_trials=1):
        rates = []
        spike_times = self.spike_times(parameters, num_trials=num_trials)
        # TODO: this makes some assumptions about the output of spike_times
        sims = spike_times.groupby('path')[[c for c in spike_times if c not in ['path', terms.CELL_ID, 'timestamps']]].apply(lambda df: df.iloc[0])
        nspikes = spike_times.groupby(['path', terms.CELL_ID])['timestamps'].count()
        nspikes.name = terms.FIRING_RATE
        nspikes /= (STIM_TIME / 1000)
        nspikes = nspikes.reset_index()
        nspikes[sims.columns] = sims.loc[nspikes['path']].values
        # ensure 0 rates present for neurons
        nodes = nspikes['gid'].unique()
        added = []
        # TODO: tuple parameter values really are a nightmare
        for path, df in nspikes.groupby('path'):
            allr = pd.DataFrame({
                terms.FIRING_RATE: 0.,
                terms.CELL_ID: nodes,
                'path': path,
                **{col: [value] * len(nodes) for col, value in df[sims.columns].iloc[0].items()}
            }).set_index(terms.CELL_ID)
            bygid = df.set_index(terms.CELL_ID)[terms.FIRING_RATE]
            allr.loc[bygid.index, terms.FIRING_RATE] = bygid.values
            added.append(allr.reset_index())
        nspikes = pd.concat(added)

        if terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY in parameters and parameters[terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY].iloc[0] == 'optimal':
            # TODO: would be more efficient to have a characterization that is saved for all cells,
            #   including preferred temporal frequency and orientation
            assert len(parameters[terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY].unique() == 0)
            pref_tf = nspikes.set_index(terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY).groupby(terms.CELL_ID)[terms.FIRING_RATE].idxmax()
            nspikes = nspikes.set_index([terms.CELL_ID, terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY]).loc[
                zip(pref_tf.index, pref_tf.values)
            ].reset_index()
        return nspikes.reset_index()

    def orientation_selectivity(self, parameters):
        nspikes = self.firing_rate(parameters, num_trials=3)
        if self.shuffle:
            rng = np.random.default_rng(seed=0)
            ori_by_sim = nspikes.groupby(['path'])[terms.VISUAL_STIMULUS + terms.STIM_ORIENTATION].max()
            sf = nspikes.groupby(['path'])[terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY].max()
            for _, obs in ori_by_sim.groupby(sf):
                # shuffle simulation orientations
                #sims_per_ori = obs.value_counts()
                ori_by_sim[obs.index] = rng.permutation(obs.values)
            #ori_by_sim[:] = rng.permutation(ori_by_sim.values)
            nspikes[terms.VISUAL_STIMULUS + terms.STIM_ORIENTATION] = ori_by_sim.loc[nspikes['path']].values
        nspikes[['pop', terms.CELL_ID]] = list(nspikes[terms.CELL_ID])
        max_rates = nspikes.groupby(['pop', terms.CELL_ID])[terms.FIRING_RATE].max()
        has_fired = max_rates.index[max_rates > 0]
        nspikes = nspikes.set_index(['pop', terms.CELL_ID]).loc[has_fired].reset_index()
        print("Calculating OSI")
        ori = np.float32(nspikes[terms.VISUAL_STIMULUS + terms.STIM_ORIENTATION])
        nspikes['scaled'] = nspikes[terms.FIRING_RATE] * np.exp(                                                                                                                                       
            2 * 1j * np.deg2rad(ori))
        grped = nspikes.groupby(['pop', terms.CELL_ID])
        osi = np.abs(grped['scaled'].sum() / grped[terms.FIRING_RATE].sum())
        osi.name = terms.ORIENTATION_SELECTIVITY

        out = []
        # TODO: wierd that this should happen here
        #   really should be a part of the circuit model at the end
        #   should be able to declaratively define orientation selectivity, then the boilerplate is handled
        # I think maybe the model should just define which entities have a particular property,
        #  calculate that property for all of them, and then give it
        for i, row in parameters.iterrows():
            row[terms.COLUMN_RADIUS] = 300
            cellids = pd.MultiIndex.from_tuples(self.circuit_model.cells(row), names=['pop', terms.CELL_ID])
            out.append(pd.DataFrame({
                terms.ORIENTATION_SELECTIVITY: osi.loc[osi.index.intersection(cellids)]}).assign(**row))
        return pd.concat(out).reset_index().drop(columns='pop')


def make_grating_cmd(circuit_dir, script, simpath, lgn_simpath, width, height, stimulus):
    drift_speed = (stimulus[terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY] / stimulus[terms.VISUAL_STIMULUS + terms.SPATIAL_FREQUENCY]) / 1000
    cmd = [
        'bash', str(script), 
        str(circuit_dir), str(simpath), str(lgn_simpath),
        '--start_time', f'{GRAY_SCREEN_TIME}', # always gray screen first
        '--end_time', f'{GRAY_SCREEN_TIME + STIM_TIME}', # simulate 2.5s of stimulus
        '--frame_rate', '500', # default
        '--angle_azimuth', str(width),
        '--angle_elevation', str(height),
        '--horizontal_resolution',  str(width), # assume 1 pixel / degree 
        '--vertical_resolution', str(height), # assume 1 pixel / degree
        '--visual_stimulus', 'drifting grating',
        '--drift_speed', str(float(drift_speed)),
        '--spatial_frequency', str(float(stimulus[terms.VISUAL_STIMULUS + terms.SPATIAL_FREQUENCY])),
        '--orientation', str(float(stimulus[terms.VISUAL_STIMULUS + terms.STIM_ORIENTATION])),
        '--contrast', str(float(stimulus[terms.VISUAL_STIMULUS + terms.CONTRAST]))
    ]
    return cmd


def make_gray_cmd(circuit_dir, script, simpath, lgn_simpath, width, height, stimulus):
    cmd = [
        'bash', str(script), 
        str(circuit_dir), str(simpath), str(lgn_simpath),
        '--start_time', f'{GRAY_SCREEN_TIME + STIM_TIME}', 
        '--end_time', f'{GRAY_SCREEN_TIME + STIM_TIME}',
        '--frame_rate', '500', # default
        '--angle_azimuth', str(width),
        '--angle_elevation', str(height),
        '--horizontal_resolution',  str(width), # assume 1 pixel / degree 
        '--vertical_resolution', str(height), # assume 1 pixel / degree
        '--visual_stimulus', 'drifting grating',
        '--drift_speed', '0.25',
        '--spatial_frequency', '0.04',
        '--orientation', '0.0',
        '--contrast', '1.0'
    ]
    return cmd

def make_ni_cmd(circuit_dir, script, simpath, lgn_simpath, width, height, stimulus):
    cmd = [
        'bash', str(script), 
        str(circuit_dir), str(simpath), str(lgn_simpath),
        '--visual_stimulus', 'natural-images'
    ]
    return cmd


construct_command = {
    'drifting grating': make_grating_cmd,
    'gray': make_gray_cmd,
    'natural-images': make_ni_cmd
}

def _read_parquet(filename):
    try:
        return pd.read_parquet(filename, engine='pyarrow')
    except OSError as ose:
        try: 
            return pd.read_parquet(filename, engine='fastparquet')
        except OSError as osse:
            raise OSError(
                f"Failed to read file at {filename}") from osse

def launch(circuit_dir, script, simpath, lgn_simpath, stimulus, width, height):
    # TODO: Each of these should have a 'translator' function
    # TODO: ideally the stimulus is a video + metadata
    #  created as a part of the validation.
    # how to deal with multiple windows within the video?
    # they should be split into different simulations
    # indeed, a given stimulus video should be
    # represented as multiple stimulus conditions
    # but wait - no! what about natural images?
    # that should absolutely not be split by
    # condition

    stimulus_type = _get_stimulus_type(stimulus)
    cmd = construct_command[stimulus_type](circuit_dir, script, simpath, lgn_simpath, width, height, stimulus)
    methods = []
    methods_path = simpath / 'methods.json'
    if terms.VOLTAGE_CLAMP in stimulus:
        methods += [{'type': 'voltage_clamp', 'voltage': stimulus[terms.VOLTAGE_CLAMP], 'nodes': {'region': stimulus[terms.REGION]}}]
    if stimulus_type == 'gray':
        # these kinds of stimuli are for cortico-cortical compensation calibration
        # need conductances into all neurons, not just central column
        methods += [{'type': 'measure', 'vars': ['V_m', 'I'], 'nodes': {'region': 'VISp'}}] # TODO: parameterized
    if methods:
        methods_path.write_text(json.dumps(methods))
    subprocess.run(cmd, check=True)


def _recorded_region_is_silenced(stimulus):
    if terms.SILENCED + terms.REGION not in stimulus:
        return False
    if stimulus[terms.SILENCED + terms.REGION] != stimulus[terms.REGION]:
        return False
    return True


def extract_dimensions(stimulus):
    azimuth = _tuplify_interval(stimulus[terms.VISUAL_STIMULUS + terms.ANGLE_AZIMUTH])
    elevation = _tuplify_interval(stimulus[terms.VISUAL_STIMULUS + terms.ANGLE_ELEVATION])
    if np.mean(azimuth) != 0 or np.mean(elevation) != 0:
        raise NotImplementedError(
            "Simulations assume the stimulus is centered on the center of the visual field."
            " This is not the case in this experiment. \n"
            f'{elevation}, {azimuth}'
        )

    width = azimuth[1] - azimuth[0]
    height = elevation[1] - elevation[0]
    return width, height


def _tuplify_interval(ival):
    return (ival.left, ival.right)


def _get_stimulus_type(stimulus):
    return stimulus[terms.VISUAL_STIMULUS].replace(
        'sinusoidal grating',
        'drifting grating'
    ).replace(
        'bar grating',
        'drifting grating'
    )


def choose_sim_path(sim_dir, stimulus, width, height, trial_num):
    stimulus_type = _get_stimulus_type(stimulus)
    if stimulus_type == 'drifting grating':
        subdir = (f'ori{float(stimulus[terms.VISUAL_STIMULUS + terms.STIM_ORIENTATION])}'
                  f'_sf{float(stimulus[terms.VISUAL_STIMULUS + terms.SPATIAL_FREQUENCY])}'
                  f'_tf{float(stimulus[terms.VISUAL_STIMULUS + terms.TEMPORAL_FREQUENCY])}'
                  f'_cont{float(stimulus[terms.VISUAL_STIMULUS + terms.CONTRAST])}'
                  f'_dims{width}x{height}')
    elif stimulus_type == 'gray':
        subdir = f'dims{width}x{height}'
    elif stimulus_type == 'natural-images':
        subdir = f'dims{width}x{height}'
    else:
        raise NotImplementedError() 
    return sim_dir / stimulus_type.replace(" ", "_") / subdir / f'trial{trial_num}'

