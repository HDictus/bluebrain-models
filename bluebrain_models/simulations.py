"""Methods for finding simulations and extracting results from them."""
import time
import warnings
from pathlib import Path

import json
import pandas as pd
import numpy as np
from analysis_neuro import terms
from vision_analyses import terms as vissim
from blueetl.analysis import Analyzer
from blueetl.cache import CacheError
from bluebrain_models.parameter_utils import ParameterWarning


SIM_PARAMS = {
    term: term.description
    for term in [terms.START_TIME, terms.END_TIME, terms.VISUAL_STIMULUS, terms.STIM_ORIENTATION]
}


class SimFilter:
    """Find simulations according to parameters."""

    def __init__(self, circuit_model):
        """Initialize.

        Arguments:
            circuit_model: the BBPCircuitModel this belongs to.
        """
        def ignore_param(simulations, _):
            """For now we just assume this param matches all sims."""
            return simulations

        self._filters = {
            terms.VISUAL_STIMULUS: ignore_param,
            terms.START_TIME: ignore_param,
            terms.END_TIME: ignore_param,
            terms.STIM_ORIENTATION: self._stim_orientation_filter,
            terms.EXTRACELLULAR_CA_CONCENTRATION: self._ca_concentration_filter,
        }

        self._circuit_model = circuit_model
        self._campaign_path = None
        self._campaign_target = None
        self._cache_dir = None

    def __call__(self, parameters, analyzer):
        """Retrieve ids of simulations matching parameters."""
        repo = analyzer.repo
        sims = repo.simulations.df
        for param, value in parameters.items():
            if param not in self._circuit_model.SUPPORTED_PARAMS:
                warnings.warn(
                    ParameterWarning(
                        f"unknown parameter {param}. ignoring.\n"
                        "Assumption: all simulation satisfy"
                        f" the requirement {param}: {value}"
                    )
                )
                continue
            if param in self._filters:
                sims = self._filters[param](sims, parameters)
        return sims["simulation_id"]

    def _ca_concentration_filter(self, simulations, params):
        return simulations[simulations['extracellular_calcium'] == params[
            terms.EXTRACELLULAR_CA_CONCENTRATION]]

    def _dep_noise_filter(self, simulations, params):
        return simulations[simulations['noise_percent'] == params[
            terms.PERCENT_DEPOLARIZING_NOISE]]

    def use_campaign(self, path: str, target: str):
        """Search for simulations in the specified campaign."""
        self._campaign_path = path
        self._campaign_target = target
        self._cache_dir = Path(path).parent

    def _get_duration(self, campaign_path):
        try:
            return json.load(open(campaign_path, encoding='UTF-8'))['attrs']['duration']
        except KeyError:
            return json.load(open(campaign_path, encoding='UTF-8'))['attrs']['DURATION']

    def _get_time_windows(self, parameters):
        starts = np.zeros((len(parameters)))
        ends = np.zeros((len(parameters)))

        if terms.START_TIME in parameters:
            starts[:] = parameters[terms.START_TIME].values
        else:
            starts[:] = 0

        if terms.END_TIME in parameters:
            ends[:] = parameters[terms.END_TIME].values
        else:
            ends[:] = self._get_duration(self._campaign_path)
        return sorted(list(set(zip(starts, ends))))

    def create_analyzer(self, parameters, campaign_path=None):
        """Create a BlueETL analyzer for a simulation campaign."""
        if campaign_path is None and self._campaign_path is None:
            raise NotImplementedError(
                "Specify a campaign to use with this circuit model. "
                " finding campaigns automatically is not yet supported"
            )

        timewindows = self._get_time_windows(parameters)

        windows = {
            "win" + "_".join([str(mn), str(mx)]): {"bounds": [int(mn), int(mx)]}
            for mn, mx in timewindows
        }
        winstring = "".join(windows.keys())

        cache_dir = (
            Path(self._cache_dir) / f"rates_{self._campaign_target}_{winstring}"
        )

        config = {
            "simulation_campaign": str(self._campaign_path),
            "output": str(cache_dir),
            "extraction": {
                "neuron_classes": {"All": {}},
                # As blueetly uses pyyaml, numpy types need to be converted to base python types
                # below, np.int16 to int
                "windows": windows,
                "limit": None,
                "target": self._campaign_target,
            },
            "analysis": {
                "features": [
                    {
                        "type": "multi",
                        "groupby": [
                            "simulation_id",
                            "circuit_id",
                            "neuron_class",
                            "window",
                        ],
                        "function": (
                            "blueetl.external.bnac.calculate_features" ".calculate_features_multi"
                        ),
                        "params": {"export_all_neurons": True},
                    }
                ]
            },
        }
        elapsed = 0
        interval = 2
        timeout = 60

        latest_ce = None
        while elapsed < timeout:
            try:
                analyzer = Analyzer(config)
                analyzer.extract_repo()
                analyzer.calculate_features()
                return analyzer
            except CacheError as cache_error:
                elapsed += interval
                time.sleep(interval)
                latest_ce = cache_error
        raise IOError("Timeout trying to access cache: " + str(latest_ce))

    def _stim_orientation_filter(self, simulations, params) -> pd.DataFrame:
        """Return those simulations with the stim orientation in params."""
        return simulations[simulations[vissim.ORIENTATION] == params[terms.STIM_ORIENTATION]]
