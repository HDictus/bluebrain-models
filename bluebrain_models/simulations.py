"""Methods for finding simulations and extracting results from them."""
from pathlib import Path

import json
from lazy import lazy
import pandas as pd
from analysis_neuro import terms
from vision_analyses import terms as vissim
from blueetl.analysis import MultiAnalyzer


SIM_PARAMS = {
    term: term.description
    for term in [terms.START_TIME, terms.END_TIME, terms.VISUAL_STIMULUS, terms.STIM_ORIENTATION]
}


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

    @lazy
    def drifting_gratings(self):
        """Campaign in which a video of drifting gratings is presented to the subject.

        The loaded config should have one neuron_class per population, with the same name
        as the population.
        """
        config_path = Path(
            self._simulation_analysis_configs.get(
                'drifting-gratings',
                self.sims_path / 'drifting-gratings' / 'etl' / 'config.json'))

        analyzer = MultiAnalyzer.from_config(
            json.loads(config_path.read_text('utf-8')),
            config_path.parent / 'cache'
        )
        analyzer.spikes.calculate_features()
        return analyzer

    def _choose_campaign(self, parameters):
        """Choose the appropriate simulation campaign and window for the provided parameters."""
        if (
            terms.VISUAL_STIMULUS in parameters
            and parameters[terms.VISUAL_STIMULUS] == 'sinusoidal grating'
        ):
            return self.drifting_gratings, 'stimulus'
        raise NotImplementedError(f"No campaign registered for {parameters}.")

    def __call__(self, parameters):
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
