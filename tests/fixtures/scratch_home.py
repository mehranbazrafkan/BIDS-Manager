"""A scratch home folder for BIDS Manager commands run as SUBPROCESSES.

A command with no dataset logs to ``~/.bidsmgr/logs``. The autouse fixture in
``tests/conftest.py`` patches that inside the test process only, so a test
that starts ``python -m bidsmgr.cli...`` must give the child a home of its
own, or the run lands in the real ``~/.bidsmgr/logs`` of whoever runs the
suite. The app keeps only the newest 200 logs there, so test runs used to
push the user's own logs out (``active/CROSS_PLATFORM_TESTBENCH.md``).
"""

from __future__ import annotations

import os
from pathlib import Path

from tests.fixtures import sample_data


def scratch_home_env(where: Path) -> dict[str, str]:
    """The current environment with the home folder in ``where/scratch_home``
    (``HOME`` and, for Windows, ``USERPROFILE``). The samples' download cache
    keeps pointing at the real one, so nothing is fetched again."""
    home = Path(where) / "scratch_home"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("BIDSMGR_TEST_CACHE", str(sample_data.cache_root()))
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    return env
