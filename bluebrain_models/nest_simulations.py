
import pandas as pd
import numpy as np
import subprocess
from pathlib import Path
from analysis_neuro import terms
from bluebrain_models.subset import create_subset, choose_subset_dir


class NestSimulations:
    
    SIMULATION_SCRIPTS_DIR = Path("/home/dictus/simulate")
    
    def __init__(self, nest_dir):
        self.nest_dir = nest_dir
        return
    
    def create_subset(self, cell_ids, name, exclude_edgepops=None):
        # TODO: I get the impression this should be its own object or module
        cellids = pd.DataFrame(cell_ids, columns=['pop', 'ids'])
        return create_subset(self.nest_dir, cellids, name)

    def simulate(self, stimuli, subset=None, num_trials=1):
        for stimulus in stimuli.iterrows():
            if subset is not None:
                circuit_dir = choose_subset_dir(self.nest_dir, subset)
                if not circuit_dir.exists():
                    raise IOError(f"No subset named {subset} was created")
                self.launch_simulation(stimulus, circuit_dir=circuit_dir)
                return
            raise NotImplementedError()

    def launch_simulation(self, stimulus, circuit_dir=None, trial_num=0):
        sims_dir = circuit_dir / 'simulations'
        lgn_sims_dir = (circuit_dir / 'lgn' / 'simulations')
        lgn_sims_dir.mkdir(exist_ok=True)
        sims_dir.mkdir(exist_ok=True)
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
        if simpath.exists():
            return simpath
        simpath.mkdir(parents=True, exist_ok=True)
        script = self.SIMULATION_SCRIPTS_DIR / 'simulate.bash'
        launch(circuit_dir, script, simpath, lgn_simpath, stimulus, width, height)
        return simpath

    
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
    subprocess.run([
        'bash', str(script), 
        str(circuit_dir), str(simpath), str(lgn_simpath),
        '--start_time', '500', # always gray screen first
        '--end_time', '3000', # simulate 2.5s of stimulus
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
    ])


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
