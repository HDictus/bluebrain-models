
import pandas as pd
import numpy as np
import subprocess
import json
from pathlib import Path
from analysis_neuro import terms
from bluebrain_models.subset import create_subset, choose_subset_dir

# TODO: refactor, this is very.... implementation-y?

GRAY_SCREEN_TIME = 500 # ms of gray screen before stimulus
STIM_TIME = 2500 # duration of stimulus in ms

class NestSimulations:
    
    SIMULATION_SCRIPTS_DIR = Path("/home/dictus/simulations")
    
    def __init__(self, nest_dir, circuit_model=None):
        self.nest_dir = nest_dir
        self.circuit_model = circuit_model
        return
    
    def __call__(self, parameters):
        simulation_params =  parameters[terms.STIMULUS].df.assign(**parameters)
        return self.simulate(simulation_params) # TODO: cannot necessarily do this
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

    def simulate(self, stimuli, subset=None, num_trials=1):
        simulations_df = []
        for i, stimulus in stimuli.iterrows():
            if subset is not None:
                circuit_dir = choose_subset_dir(self.nest_dir, subset)
                if not circuit_dir.exists():
                    raise IOError(f"No subset named {subset} exists.")
                simpath = self.launch_simulation(stimulus, circuit_dir=circuit_dir)
                continue
            simpath = self.launch_simulation(stimulus, circuit_dir=self.nest_dir)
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
            
        lgn_sims_dir = (circuit_dir / 'lgn' / 'simulations')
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
        for i, pathdata in paths.iterrows():
            data = pd.read_parquet(pathdata['path'] / 'measurements.parquet')
            data = data[data['times'] > GRAY_SCREEN_TIME] # restrict to stimulus part of sim
            data['node_id'] = [(pop, nid) for pop, nid in data[['population', 'node_id']].values]
            for k, v in pathdata.items():
                if isinstance(v, tuple):
                    pathdata[k] = [v] * len(data) 
            out.append(data[['node_id', 'I', 'times']].rename(
                columns={'node_id': terms.CELL_ID,
                         'times': 'time',
                         'I': terms.SOMATIC_CURRENT}).assign(**pathdata)
            )
        return pd.concat(out)
    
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

    drift_speed = (stimulus[terms.TEMPORAL_FREQUENCY] / stimulus[terms.SPATIAL_FREQUENCY]) / 1000
    # TODO: should save command and stimulus as metadata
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
        '--visual_stimulus', str(stimulus_type),
        '--drift_speed', str(float(drift_speed)),
        '--spatial_frequency', str(float(stimulus[terms.SPATIAL_FREQUENCY])),
        '--orientation', str(float(stimulus[terms.STIM_ORIENTATION])),
        '--contrast', str(float(stimulus[terms.CONTRAST]))
    ]

    if terms.VOLTAGE_CLAMP in stimulus:
        methods_path = simpath / 'methods.json'
        methods = [{'type': 'voltage_clamp', 'voltage': stimulus[terms.VOLTAGE_CLAMP], 'nodes': {'region': stimulus[terms.REGION]}}]
        methods_path.write_text(json.dumps(methods))
    subprocess.run(cmd, check=True)

def _recorded_region_is_silenced(stimulus):
    if terms.SILENCED + terms.REGION not in stimulus:
        return False
    if stimulus[terms.SILENCED + terms.REGION] != stimulus[terms.REGION]:
        return False
    return True

def extract_dimensions(stimulus):
    azimuth = stimulus[terms.ANGLE_AZIMUTH]
    elevation = stimulus[terms.ANGLE_ELEVATION]
    if np.mean(azimuth) != 0 or np.mean(elevation) != 0:
        raise NotImplementedError(
            "Simulations assume the stimulus is centered on the center of the visual field."
            " This is not the case in this experiment. \n"
            f'{elevation}, {azimuth}'
        )

    width = azimuth[1] - azimuth[0]
    height = elevation[1] - elevation[0]
    return width, height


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
        subdir = (f'ori{float(stimulus[terms.STIM_ORIENTATION])}'
                  f'_sf{float(stimulus[terms.SPATIAL_FREQUENCY])}'
                  f'_tf{float(stimulus[terms.TEMPORAL_FREQUENCY])}'
                  f'_cont{float(stimulus[terms.CONTRAST])}'
                  f'_dims{width}x{height}')
    else:
        raise NotImplementedError()       
    return sim_dir / stimulus_type.replace(" ", "_") / subdir / f'trial{trial_num}'

