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
            terms.TEMPORAL_FREQUENCY: self._stim_tf_filter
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
        analyzer.spikes.calculate_features()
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
        analyzer.spikes.calculate_features()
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
        analyzer, window = self._choose_campaign(parameters)
        simulations = analyzer.spikes.repo.simulations.df
        self._add_attrs_to_df(analyzer, simulations)
        sim_ids = set(simulations.simulation_id)
        for param, _ in parameters.items():
            if param in self._filters:
                filtered_sim_ids = self._filters[param](simulations, parameters)
                sim_ids = sim_ids.intersection(set(filtered_sim_ids.values))
        features = analyzer.spikes.features.by_gid.df.reset_index()\
            .rename(columns={'neuron_class': 'population'})
        selected = features.etl.q({
            'simulation_id': sim_ids,
            'window': window})
        if vissim.DRIFT_SPEED in selected:
            selected[terms.TEMPORAL_FREQUENCY] =\
                selected[vissim.DRIFT_SPEED]\
                * selected[vissim.SPATIAL_FREQUENCY] * 1000
        return selected.rename({vissim.ORIENTATION: terms.STIM_ORIENTATION})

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
