"""Methods for finding simulations and extracting results from them."""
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
    

    def response_correlation_matrix(self, params: dict):
        """Create a table of pairwise response correlations for simulations satisfying params.
        
        The result is cached alongside the analysis config of the simulation campaign in question.
        """
        # TODO: it really would be best to have a definition (and fast implementation) 
        #  of response correlation in analysis-neuro
        #  we could make a method that computes rcorr very quickly from a firing rate df
        #  and then use it here.
        campaign, windows = self._choose_campaign(params)
        response_correlation_path = Path(campaign.cache_path, 'response_correlation.h5')
        if not response_correlation_path.exists():
            raise FileNotFoundError(
                f"The file {response_correlation_path} does not exist. It needs to be generated first.
                see circuits.simulation_analysis.CalculateResponseCorrelation from the circuits-team-workflow package")
        return pd.read_hdf(response_correlation_path)  

    def _choose_campaign(self, parameters):
        """Choose the appropriate simulation campaign and window for the provided parameters."""
        if terms.VISUAL_STIMULUS in parameters:
            if parameters[terms.VISUAL_STIMULUS] == 'sinusoidal grating':
                return self.drifting_gratings, 'stimulus'
            if parameters[terms.VISUAL_STIMULUS] == 'natural-images':
                return self.natural_images, None
        raise NotImplementedError(f"No campaign registered for {parameters}.")

    def __call__(self, parameters: dict):
        """Retrieve a dataframe of features for simulations matching parameters."""
        analyzer, window = self._choose_campaign(parameters)
        simulations = analyzer.spikes.repo.simulations.df
        sim_ids = set(simulations.simulation_id)
        for param, _ in parameters.items():
            if param in self._filters:
                filtered_sim_ids = self._filters[param](simulations, parameters)
                sim_ids = sim_ids.intersection(set(filtered_sim_ids.values))
        features = analyzer.spikes.features.by_gid.df.reset_index()\
            .rename(columns={'neuron_class': 'population'})
        return features.etl.q({
            'simulation_id': sim_ids,
            'window': window})

    def _stim_orientation_filter(self, simulations, params) -> pd.DataFrame:
        """Return those simulations with the stim orientation in params."""
        return simulations[simulations[vissim.ORIENTATION] == params[terms.STIM_ORIENTATION]]\
            .simulation_id
