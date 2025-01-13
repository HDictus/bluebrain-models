"""Methods for finding simulations and extracting results from them."""

# TODO: completely revamp this. Use blueetl only for getting spikes.
#  for all else, calculate yoursefl.
from pathlib import Path

import json
from lazy import lazy
import pandas as pd
import numpy as np
from analysis_neuro import terms
from vision_analyses import terms as vissim
from vision_analyses import stimulus_io
from blueetl.analysis import MultiAnalyzer
import multiprocessing
# try https://github.com/bukson/nancorrmp


SIM_PARAMS = {
    term: term.description
    for term in [terms.START_TIME, terms.END_TIME, terms.VISUAL_STIMULUS, terms.STIM_ORIENTATION]
}

def _corr_column(input_tuple):
    """Compute correlation coefficient of column with all other columns in the dataframe"""
    dataframe, column = input_tuple
    corr = np.corrcoef(dataframe.values, dataframe[column].values)
    return corr

class SimFilter:
    """Find simulations according to parameters."""

    def __init__(self, circuit_model, simulation_analysis_configs=None):
        """Initialize.

        Arguments:
            circuit_model: the BBPCircuitModel this belongs to.
            simulation_analysis_configs (optional): a dict of paths to json config files
                used for blueetl MultiAnalyzer objects.
                When no path is provided for a given simulation campaign
                the following default is used:
                <circuit_path>.parent / 'simulations' / <campaign name> / etl / config.json
        """
        if simulation_analysis_configs is None:
            self._simulation_analysis_configs = {}
        else:
            self._simulation_analysis_configs = {**simulation_analysis_configs}

        def ignore_param(simulations, _):
            """For now we just assume this param matches all sims."""
            return simulations.simulation_id

        self._filters = {
            terms.VISUAL_STIMULUS: ignore_param,
            terms.START_TIME: ignore_param,
            terms.END_TIME: ignore_param,
            terms.STIM_ORIENTATION: self._stim_orientation_filter,
            terms.TEMPORAL_FREQUENCY: self._stim_tf_filter,
        }

        self._circuit_model = circuit_model

    @property
    def sims_path(self):
        """Default path containing simulations for a model."""
        return self._circuit_model.config_path.parent / 'simulations'

    def _analysis_config_path(self, name):
        return Path(
            self._simulation_analysis_configs.get(
                name,
                self.sims_path / name / 'etl' / 'config.json'))

    def _choose_analyzer(self, name):
        config_path = self._analysis_config_path(name)
        analyzer = MultiAnalyzer.from_config(
            json.loads(config_path.read_text('utf-8')),
            config_path.parent / 'cache'
        )
        analyzer.config_path = config_path
        return analyzer


    def spikes(self, campaign_name, include_sim_data=True):
        simulations = self.sims(campaign_name).set_index('simulation_id')
        with self._choose_analyzer(campaign_name) as analyzer:
            spikes = analyzer.spikes.repo.spikes.df.copy()
            if not include_sim_data:
                return spikes
            spikes[simulations.columns] = simulations.loc[spikes['simulation_id']].values
            windows = analyzer.spikes.repo.windows.df
            # TODO: wtf
            spikes['duration'] = windows.groupby('window')['duration'].mean().loc[spikes['window']].values
            return spikes

    def sims(self, campaign_name):
        with self._choose_analyzer(campaign_name) as analyzer:
            simulations = analyzer.spikes.repo.simulations.df
            self._add_attrs_to_df(analyzer, simulations)
            stimuli = []
            for sim, properties in simulations.iterrows():
                stimulus = properties[vissim.VISUAL_STIMULUS]
                if stimulus.endswith('.npy'):
                    stim_properties = stimulus_io.load_stimulus(Path(stimulus).parent)
                    stimuli.append(stim_properties)
            if len(stimuli) > 0:
                stimuli = pd.DataFrame(stimuli)
                simulations[stimuli.columns] = stimuli
            return simulations #_translate_sim_params(simulations)

    def firing_rate(self, campaign_name):
        spikes = self.spikes(campaign_name)
        nspikes = spikes.groupby(['window', 'neuron_class', 'gid', 'simulation_id'])['time'].count()
        dur = spikes.groupby(['window'])['duration'].mean()
        nspikes /= dur / 1000 # ms to s
        nspikes.name = terms.FIRING_RATE
        rate_df = nspikes.reset_index()
        sims = self.sims(campaign_name).set_index('simulation_id')
        rate_df[sims.columns] = sims.loc[rate_df['simulation_id']].values
        return rate_df
        
    @lazy
    def drifting_gratings(self):
        """Campaign in which a video of drifting gratings is presented to the subject.

        The loaded config should have one neuron_class per population, with the same name
        as the population.
        """
        config_path = self._analysis_config_path('drifting-gratings')

        analyzer = MultiAnalyzer.from_config(
            json.loads(config_path.read_text('utf-8')),
            config_path.parent / 'cache'
        )
        # analyzer.spikes.calculate_features()
        analyzer.config_path = config_path
        return analyzer
    
    @lazy
    def natural_images(self):
        # TODO: code duplication - can go in a method
        config_path = self._analysis_config_path('natural-images')
        analyzer = MultiAnalyzer.from_config(
            json.loads(config_path.read_text('utf-8')),
            config_path.parent / 'cache'
        )
        #analyzer.spikes.calculate_features()
        # TODO: this also ought to be put in one place to ensure that all generated
        #  campaigns have a config path
        # TODO: actually, better to just use cache path
        analyzer.config_path = config_path
        return analyzer

    @lazy
    def circular_gratings(self):
        # TODO: code duplication - can go in a method
        config_path = self._analysis_config_path('circular-gratings')
        analyzer = MultiAnalyzer.from_config(
            json.loads(config_path.read_text('utf-8')),
            config_path.parent / 'cache'
        )
        analyzer.spikes.calculate_features()
        # TODO: this also ought to be put in one place to ensure that all generated
        #  campaigns have a config path
        # TODO: actually, better to just use cache path
        analyzer.config_path = config_path
        return analyzer
    
    def _choose_campaign(self, parameters):
        """Choose the appropriate simulation campaign and window for the provided parameters."""
        # TODO: should only have to deal with visual stimulus - fix in analysis-neuro
        if terms.VISUAL_STIMULUS in parameters:
            if parameters[terms.VISUAL_STIMULUS] == 'sinusoidal grating':
                return self.drifting_gratings, 'stimulus'
            if parameters[terms.VISUAL_STIMULUS] == 'circular-grating':
                return self.circular_gratings, 'stimulus'
        if terms.STIMULUS in parameters:
            if parameters[terms.STIMULUS] == 'natural-images':
                return self.natural_images, self.natural_images.spikes.repo.windows.df['window']
        raise NotImplementedError(f"No campaign registered for {parameters}.")
        
    
    def __call__(self, parameters: dict):
        """Retrieve a dataframe of features for simulations matching parameters."""
        sims = self.sims(parameters[terms.VISUAL_STIMULUS])
        simids = sims['simulation_id'].unique()
        for param in parameters.keys():
            if param in self._filters:
                newsimids = self._filters[param](sims, parameters)
                simids = np.intersect1d(simids, newsimids)
        return simids

    def _add_attrs_to_df(self, analyzer, simulations_df):
        ana_config = json.loads(analyzer.config_path.read_text())
        campaign_config = json.loads(Path(ana_config['simulation_campaign']).read_text())
        for attr, value in campaign_config['attrs'].items():
            simulations_df[attr] = value

    def _stim_orientation_filter(self, simulations, params) -> pd.DataFrame:
        """Return those simulations with the stim orientation in params."""
        return simulations[simulations[vissim.ORIENTATION] == params[terms.STIM_ORIENTATION]]\
            .simulation_id

    def _stim_tf_filter(self, simulations, params) -> pd.DataFrame:
        """Return those simulations with the stim orientation in params."""
        drift_speed = params[terms.TEMPORAL_FREQUENCY] / simulations[vissim.SPATIAL_FREQUENCY]
        return simulations[simulations[vissim.DRIFT_SPEED] * 1000 == drift_speed]\
            .simulation_id

    def _stim_radius_filter(self, simulations, params):
        stim = simulations[[vissim.VISUAL_STIMULUS, 'simulation_id']]
        sim_ids = []
        for stimulus, simid in stim.values:
            assert stimulus.endswith('npy')
            path = Path(stimulus)
            metadata = json.loads((path.parent / 'metadata.json').read_text())
            print(metadata["radius of stimulus center (degrees)"])
            if metadata["radius of stimulus center (degrees)"] == params[terms.STIMULUS_RADIUS]:
                sim_ids.append(simid)
        return pd.Series(sim_ids)
                


#def _translate_sim_params(simulations):
#    new_sims = simulations.copy()
#    for param, getter in {
#            terms.TEMPORAL_FREQUENCY: lambda df: df[vissim.DRIFT_SPEED] * df[vissim.SPATIAL_FREQUENCY] * 1000,
#            terms.STIM_ORIENTATION: lambda df: df[vissim.ORIENTATION]
#    }:
#        new_sims[param] = getter(new_sims)
#    return new_sims
