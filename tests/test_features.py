from pathlib import Path

import numpy as np
import pandas as pd

from bluebrain_models.features import firing_rates_to_OSI

TEST_DATA_DIR = Path(__file__).parent / "abi_data"
# stimulus start and end in the allen-brain-institute data
ABI_START = 500
ABI_END = 3000


class Test_firing_rates_to_OSI:
    def test_OSI_compared_to_ABI_values(self):
        abi_rates = pd.read_csv(TEST_DATA_DIR / "abi_test_rates.csv")[
            ['Avg_rate(Hz)', 'DG_angle', 'node_id']]
        osi = firing_rates_to_OSI(abi_rates, "Avg_rate(Hz)", "DG_angle", "osi")
        abi_results = pd.read_csv(TEST_DATA_DIR / "abi_test_results.csv").set_index(
            "node_id"
        )
        np.testing.assert_array_almost_equal(
            osi.groupby("node_id")["osi"].mean().values, abi_results["OSI"].values
        )

    def test_OSI_from_firing_rates_per_orientation(self):
        ncells = 2
        rates_data = pd.DataFrame(
            {
                "orientation": list(range(0, 360, 90)) * ncells,
                "rate": [3, 1, 3, 1, 1, 0, 0, 0],
                "gid": [0, 0, 0, 0, 1, 1, 1, 1],
            }
        )
        osi = firing_rates_to_OSI(rates_data, "rate", "orientation", "osi")
        osi_series = osi.set_index("gid")["osi"]
        assert osi_series[0] == np.abs(
            (
                3
                + 1 * np.exp(np.pi * 1j)
                + 3 * np.exp(np.pi * 2 * 1j)
                + 1 * np.exp(3 * np.pi * 1j)
            )
            / (3 + 1 + 3 + 1)
        )
        assert osi_series[1] == 1
