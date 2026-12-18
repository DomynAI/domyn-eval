from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from domyn_eval import prefetch as prefetch_module
from domyn_eval.cli import cli
from domyn_eval.drivers.run.base import BaseRunDriver
from domyn_eval.prefetch import prefetch_environments

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))
    return tmp_path / "runs"


@pytest.fixture
def calls() -> list[tuple]:
    return []


@pytest.fixture(autouse=True)
def failing(calls: list[tuple], monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Fake run drivers recording their steps; ``failing[suite][step]`` makes that step raise."""
    failures: dict[str, str] = {}

    def driver_class(suite: str) -> type[BaseRunDriver]:
        class FakeDriver(BaseRunDriver):
            @property
            def suite(self) -> str:
                return suite

            def _step(self, step: str) -> None:
                calls.append((step, suite))
                if failures.get(suite) == step:
                    msg = f"{suite} {step} failed"
                    raise RuntimeError(msg)

            def setup(self) -> None:
                self._step("setup")

            def prefetch_tokenizer(self) -> None:
                self._step("tokenizer")

            def prefetch(self) -> None:
                self._step("prefetch")

            def build_command(self) -> list[str]:
                msg = "prefetch must not run an entry"
                raise AssertionError(msg)

        return FakeDriver

    monkeypatch.setattr(prefetch_module, "run_driver", driver_class)
    return failures


def test_cli_prefetches_the_selected_suites(calls: list[tuple]) -> None:
    result = CliRunner().invoke(cli, ["prefetch", str(FIXTURES / "sample_config.toml"), "--suite", "lm_eval"])

    assert result.exit_code == 0, result.output
    assert calls == [("setup", "lm_eval"), ("tokenizer", "lm_eval"), ("prefetch", "lm_eval")]


def test_cli_exits_1_when_an_entry_fails(failing: dict[str, str]) -> None:
    failing["lm_eval"] = "setup"

    result = CliRunner().invoke(cli, ["prefetch", str(FIXTURES / "sample_config.toml"), "--suite", "lm_eval"])

    assert result.exit_code == 1


@pytest.fixture
def checkouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """SUITES_BASE_DIR with a checkout of bfcl only."""
    monkeypatch.setenv("SUITES_BASE_DIR", str(tmp_path))
    (tmp_path / "suites" / "domyn-bfcl").mkdir(parents=True)
    (tmp_path / "suites" / "domyn-bfcl" / "pyproject.toml").write_text("")
    return tmp_path


class Syncs:
    """The commands prefetch_environments runs and where, each exiting with ``exit``."""

    def __init__(self) -> None:
        self.ran: list[tuple[list[str], Path]] = []
        self.exit = 0

    def run(self, args: list[str], cwd: Path, check: bool) -> SimpleNamespace:
        assert not check  # a failure is reported, then the next suite is synced
        self.ran.append((args, Path(cwd)))
        return SimpleNamespace(returncode=self.exit)


@pytest.fixture
def syncs(monkeypatch: pytest.MonkeyPatch) -> Syncs:
    syncs = Syncs()
    monkeypatch.setattr(prefetch_module.subprocess, "run", syncs.run)
    return syncs


def test_environments_are_synced_in_each_checkout_and_a_missing_one_is_skipped(
    checkouts: Path, syncs: Syncs, calls: list[tuple]
) -> None:
    # bfcl and inspect have environments of their own, but the fixture creates only bfcl's folder (a pyproject.toml)
    assert not (checkouts / "suites" / "domyn-inspect").exists()

    assert prefetch_environments()

    # inspect is skipped; lm_eval runs in domyn-eval's own environment, so it has nothing to sync
    assert syncs.ran == [(["uv", "sync", "--locked", "--inexact"], checkouts / "suites" / "domyn-bfcl")]
    assert calls == []  # no driver, no dataset


@pytest.mark.usefixtures("checkouts")
def test_a_failing_environment_sync_fails_the_prefetch(syncs: Syncs) -> None:
    syncs.exit = 1

    assert not prefetch_environments()
    assert CliRunner().invoke(cli, ["prefetch", "--environments"]).exit_code == 1
