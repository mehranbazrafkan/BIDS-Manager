"""The integration tier runs every CLI verb as a real subprocess: the whole
tier gets a scratch home folder, so no run logs into the real
``~/.bidsmgr/logs`` (see ``tests/fixtures/scratch_home.py``)."""

from __future__ import annotations

import pytest

from tests.fixtures.scratch_home import scratch_home_env


@pytest.fixture(scope="session", autouse=True)
def _scratch_home(tmp_path_factory):
    env = scratch_home_env(tmp_path_factory.mktemp("integration_home"))
    with pytest.MonkeyPatch.context() as mp:
        for key in ("HOME", "USERPROFILE", "BIDSMGR_TEST_CACHE"):
            mp.setenv(key, env[key])
        yield
