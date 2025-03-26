from bluebrain_models.nest_simulations import NestSimulations
import analysis_neuro as an
import pandas as pd
import numpy as np
import pytest as pyt


def setup(tmp_path):
    # TODO: the naming/writing conventions should be confined to a module. Refactor format_circuit for this?
    LGd = pd.DataFrame({'region': 'LGd', 'node_id': range(100)}).set_index('node_id')
    LGd.to_parquet(tmp_path / 'LGd.parquet')
    VISp = pd.DataFrame({'region': 'VISp', "node_id": range(200)}).set_index('node_id')
    VISp.to_parquet(tmp_path / 'VISp.parquet')
    conns = pd.DataFrame({'@source_node': range(100), '@target_node': range(0, 200, 2)})
    conns.to_parquet(tmp_path / "LGd__VISp__chemical_synapse.parquet")
    return LGd, VISp, conns


# TODO: make subset with not all edge pops
def test_nestsimulation_makes_subset(tmp_path, monkeypatch):
    sims = NestSimulations(tmp_path)
    LGd, VISp, conns = setup(tmp_path)

    sims.create_subset(
        [('VISp', id_) for id_ in range(50, 75, 1)]
        + [('LGd', id_) for id_ in range(100)],
        "VISp_small")
    subsetdir = (tmp_path / 'subsets' / 'VISp_small')
    assert subsetdir.exists()
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / 'VISp.parquet'), VISp.loc[range(50, 75, 1)]
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / "LGd.parquet"), LGd
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / "LGd__VISp__chemical_synapse.parquet"),
        conns[np.isin(conns['@target_node'], range(50, 75, 1))]
    )
    
    called = [False]
    def check_launch(stimuli, circuit_dir=None, **kwargs):
        assert circuit_dir == subsetdir
        called[0] = True

    monkeypatch.setattr(sims, 'launch_simulation', check_launch)

    sims.simulate({}, subset="VISp_small")
    assert called[0]

def test_subset_already_exists_ignore(tmp_path):
    sims = NestSimulations(tmp_path)
    LGd, VISp, conns = setup(tmp_path)

    sims.create_subset(
        [('VISp', id_) for id_ in range(50, 75, 1)]
        + [('LGd', id_) for id_ in range(100)],
        "VISp_small")
    
    subsetdir = sims.create_subset(
        [('VISp', id_) for id_ in range(50, 75, 1)]
        + [('LGd', id_) for id_ in range(100)],
        "VISp_small")
    # still uses the old subset
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / 'VISp.parquet'), VISp.loc[range(50, 75, 1)]
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / "LGd.parquet"), LGd
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(subsetdir / "LGd__VISp__chemical_synapse.parquet"),
        conns[np.isin(conns['@target_node'], range(50, 75, 1))]
    )
    with pyt.raises(ValueError):
        sims.create_subset(
            [('VISp', id_) for id_ in range(50, 60, 1)]
            + [('LGd', id_) for id_ in range(100)],
            "VISp_small"
        )
    
def test_simulate_nonexistent_subset(tmp_path):
    sims = NestSimulations(tmp_path)
    LGd, VISp, conns = setup(tmp_path)
    with pyt.raises(IOError):
        sims.simulate({}, subset="does not exist")


def test_subset_missing_edgepop(tmp_path):
    sims = NestSimulations(tmp_path)
    LGd, VISp, conns = setup(tmp_path)
    local = pd.DataFrame({'@source_node': range(200), '@target_node': range(200)})
    local.to_parquet("VISp__VISp__chemical_synapse.parquet")
    subset_dir = sims.create_subset(
        [('VISp', id_) for id_ in range(50, 60, 1)]
        + [('LGd', id_) for id_ in range(100)],
        "thalamocortical",
        exclude_edgepops=('VISp', 'VISp')
    )
    assert not (subset_dir / "VISp__VISp__chemical_synapse.parquet").exists()