"""Tests for ``SwarmHandler.replica_job``: the Slurm job ``run --on-replica`` runs its suites in.

``scontrol`` is a fake on PATH that knows one array task, ``100_0``, running as job 101.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

import domyn_eval.swarm as swarm_driver
from domyn_eval.swarm import SwarmHandler
from tests.helpers import ModelConfigStub

MODEL = SwarmHandler.ModelType.MODEL


@pytest.fixture(autouse=True)
def scontrol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "bin" / "scontrol"
    fake.parent.mkdir()
    fake.write_text(
        '#!/bin/sh\n[ "$3" = 100_0 ] || { echo "Invalid job id specified" >&2; exit 1; }\n'
        'echo "JobId=101 ArrayJobId=100 ArrayTaskId=0 JobName=edge"\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{Path('/usr/bin')}:{Path('/bin')}")


URL = "http://node1:9000"


def _swarm(name: str = "edge-1", jobid: int | None = 100, endpoint: str | None = URL) -> SimpleNamespace:
    meta = {"jobid": jobid, "lb_jobid": 200}
    live = lambda: SimpleNamespace(url=URL)  # noqa: E731
    return SimpleNamespace(name=name, endpoint=endpoint, serving_handle=SimpleNamespace(meta=meta), serving_status=live)


def test_a_deployed_swarms_first_replica_task_is_resolved_to_its_job(swarm_handler) -> None:
    handler = swarm_handler(ModelConfigStub(model_url=URL))
    handler.fresh_swarms[MODEL] = _swarm()

    assert handler.replica_job(MODEL) == "101"


def test_a_reused_swarm_is_loaded_from_the_state_db(swarm_handler, monkeypatch: pytest.MonkeyPatch) -> None:
    handler = swarm_handler(ModelConfigStub(swarm_name="edge-1", model_url=f"{URL}/v1"))
    monkeypatch.setattr(swarm_driver.domyn_swarm, "DomynLLMSwarm", SimpleNamespace(from_state=_swarm))

    assert handler.replica_job(MODEL) == "101"


def test_a_model_no_swarm_serves_has_no_replica_job(swarm_handler) -> None:
    handler = swarm_handler(ModelConfigStub(model_url="http://somewhere:8000"))

    with pytest.raises(ValueError, match="not served by a swarm"):
        handler.replica_job(MODEL)


@pytest.mark.parametrize(("jobid", "error"), [(None, "no replica job recorded"), (999, "999_0 .* not in Slurm")])
def test_a_missing_replica_job_raises(swarm_handler, jobid: int | None, error: str) -> None:
    handler = swarm_handler(ModelConfigStub(model_url=URL))
    handler.fresh_swarms[MODEL] = _swarm(jobid=jobid)

    with pytest.raises(RuntimeError, match=error):
        handler.replica_job(MODEL)


def test_a_url_that_is_not_the_named_swarms_endpoint_has_no_replica_job(
    swarm_handler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A url edited by hand with swarm_name left behind: the step would run in another swarm's job."""
    handler = swarm_handler(ModelConfigStub(swarm_name="edge-1", model_url="http://other:8000"))
    monkeypatch.setattr(swarm_driver.domyn_swarm, "DomynLLMSwarm", SimpleNamespace(from_state=_swarm))

    with pytest.raises(ValueError, match="is not swarm edge-1's endpoint"):
        handler.replica_job(MODEL)


def test_a_reused_swarm_without_a_recorded_endpoint_is_checked_against_its_live_one(
    swarm_handler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its deploying process died before it came up: reuse fills the url from its live status, as here."""
    handler = swarm_handler(ModelConfigStub(swarm_name="edge-1", model_url=URL))
    restored = SimpleNamespace(from_state=lambda name: _swarm(name, endpoint=None))
    monkeypatch.setattr(swarm_driver.domyn_swarm, "DomynLLMSwarm", restored)

    assert handler.replica_job(MODEL) == "101"
