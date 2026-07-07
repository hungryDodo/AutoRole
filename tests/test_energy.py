import numpy as np
from autorole.sim.energy import EnergyModel
from autorole.sim.roles import load_role_behaviors
from autorole.utils.config import load_config


def test_energy_positive():
    cfg = load_config('configs/default.yaml')
    roles = load_role_behaviors(cfg)
    model = EnergyModel(cfg, roles)
    assert model.batch_energy_uJ(np.array([0,1,2,3,4])) > 0
