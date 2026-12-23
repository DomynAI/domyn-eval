# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Download what suite entries need before they can run offline, behind ``domyn-eval prefetch``."""

import logging
import subprocess
import time

from domyn_eval.config import Config, Entry, has_own_venv, registered_suites
from domyn_eval.drivers import run_driver
from domyn_eval.log import display_path
from domyn_eval.paths import suite_dir
from domyn_eval.run import _entry_config

logger = logging.getLogger(__name__)


def prefetch_environments() -> bool:
    """Install the environment of every registered suite that has one of its own, as a run's setup does.

    ``uv sync --locked --inexact`` in each suite's checkout, at its default ``path`` under ``SUITES_BASE_DIR``:
    ``--locked`` installs its uv.lock as it is. A suite without a checkout there is skipped, with a warning.

    Returns:
        Whether every install succeeded.
    """
    config = Config()
    failed = []
    for suite in registered_suites():
        if not has_own_venv(suite):
            continue
        folder = suite_dir(getattr(config.suite, suite).path)
        if not (folder / "pyproject.toml").is_file():
            logger.warning("%s: no checkout at %s; skipped", suite, display_path(folder))
            continue
        logger.info("%s: installing its environment in %s", suite, display_path(folder))
        if subprocess.run(["uv", "sync", "--locked", "--inexact"], cwd=folder, check=False).returncode != 0:
            logger.error("%s: uv sync failed in %s", suite, display_path(folder))
            failed.append(suite)
    if failed:
        logger.error("prefetch: the environments of %s failed; their errors are above", ", ".join(failed))
    return not failed


def prefetch(config: Config, entries: list[Entry]) -> int:
    """Set up the entries and download what they load, without running them.

    For each entry: its setup, its model's tokenizer if a hub id, and its suite's own prefetch.

    Args:
        config: The config; its endpoints are not needed.
        entries: The suite invocations to prefetch.

    Returns:
        The exit code: 1 if an entry failed.
    """
    config.general.run_id = config.general.run_id or f"prefetch-{int(time.time())}"
    failed = []
    for entry in entries:
        try:
            driver = run_driver(entry.suite)(_entry_config(config, entries, entry))
            driver.setup()
            driver.prefetch_tokenizer()
            driver.prefetch()
        except Exception:
            logger.exception("%s: prefetch failed", entry.label)
            failed.append(entry.label)
        else:
            logger.info("%s: prefetched", entry.label)
    if failed:
        logger.error("prefetch: failed for %s", ", ".join(failed))
    return int(bool(failed))
