from __future__ import annotations

import pytest

from asof.experiment import stores
from asof.offline import OfflineStore
from asof.sim.payments import SimConfig, SimData, simulate


@pytest.fixture(scope="session")
def world() -> SimData:
    return simulate(SimConfig(seed=3, cards=300, merchants=60, days=45))


@pytest.fixture(scope="session")
def offline(world: SimData) -> OfflineStore:
    return stores(world)
