"""Tests for the inspect run driver."""

import copy
import fcntl
import json
import os
import subprocess
import threading
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from domyn_eval.config import Config
from domyn_eval.drivers.run.inspect import InspectRunDriver, _current_editables


@pytest.fixture(autouse=True)
def runs_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point RUNS_DIR at a tmp dir so the drivers' run folders land there, not in runs/."""
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture(autouse=True)
def fresh_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test is a run of its own: nothing synced or installed yet."""
    monkeypatch.setattr(InspectRunDriver, "_installed", set())
    monkeypatch.setattr(InspectRunDriver, "_synced", False)


def _task_config(config: Config) -> dict:
    """The task TOML the driver writes for ``config``, parsed."""
    return tomllib.loads(InspectRunDriver(config)._write_inline_task_config().read_text())


def test_the_roles_are_those_the_tasks_name(config: Config) -> None:
    config.suite.inspect.custom_tasks = [
        {"task": "inspect_evals/math"},
        {"task": "inspect_evals/hle", "roles": ["grader"]},
        {"task": "inspect_evals/tau2_airline", "roles": ["user"]},
    ]
    assert InspectRunDriver(config).roles == {"user", "grader"}


def test_no_roles_when_no_task_names_one(config: Config) -> None:
    # the benchmark name alone does not decide it
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/hle"}]
    assert not InspectRunDriver(config).roles


@pytest.mark.parametrize("roles", [["judge"], "user"])
def test_a_task_names_only_known_roles(config: Config, roles: object) -> None:
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/hle", "roles": roles}]
    with pytest.raises(ValidationError, match="roles"):
        _ = InspectRunDriver(config).tasks


def test_custom_tasks_reject_unknown_keys(config: Config) -> None:
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/math", "mesage_limit": 10}]
    with pytest.raises(ValidationError, match="mesage_limit"):
        _ = InspectRunDriver(config).tasks


def test_custom_tasks_need_a_task_name(config: Config) -> None:
    config.suite.inspect.custom_tasks = [{"task": ""}]
    with pytest.raises(ValidationError):
        _ = InspectRunDriver(config).tasks


def test_task_config_forwards_fail_on_error_and_http_timeout(config: Config) -> None:
    inspect = config.suite.inspect
    inspect.fail_on_error = 0.1
    inspect.request_timeout = 2400
    inspect.custom_tasks = [{"task": "inspect_evals/mgsm"}]
    data = _task_config(config)
    assert data["general"]["fail_on_error"] == 0.1
    assert data["inspect"] == {"request_timeout": 2400}  # max_tokens comes from the model config's generation


def test_task_config_leaves_unset_retry_settings_to_domyn_inspect(config: Config) -> None:
    inspect = config.suite.inspect
    inspect.custom_tasks = [{"task": "inspect_evals/math"}]
    assert not {"max_tasks", "retry_attempts", "retry_wait"} & set(_task_config(config)["general"])

    inspect.max_tasks, inspect.retry_attempts, inspect.retry_wait = 20, 0, 30
    general = _task_config(config)["general"]
    assert general | {"max_tasks": 20, "retry_attempts": 0, "retry_wait": 30} == general


def test_task_config_passes_fail_on_error_through(config: Config) -> None:
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/math"}]
    assert "fail_on_error" not in _task_config(config)["general"]  # unset: domyn-inspect's own default applies
    # set to false it is kept: false means "never abort", not "unset"
    config.suite.inspect.fail_on_error = False
    assert _task_config(config)["general"]["fail_on_error"] is False


def test_task_config_forwards_pass_k(config: Config) -> None:
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/aime2025", "pass_k": 16}]
    assert _task_config(config)["tasks"][0]["pass_k"] == 16


def test_task_config_forwards_g_pass(config: Config) -> None:
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/aime2025", "pass_k": 16, "g_pass": True}]
    assert _task_config(config)["tasks"][0]["g_pass"] is True
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/aime2025", "pass_k": 16}]
    assert "g_pass" not in _task_config(config)["tasks"][0]  # unset: left to domyn-inspect's default


def test_task_config_keeps_task_args_types(config: Config) -> None:
    task_args = {"fewshot": 5, "challenges": ["a", "b"], "shuffle": True}
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/mmlu_5_shot", "task_args": task_args}]
    assert _task_config(config)["tasks"][0]["task_args"] == task_args


def test_task_config_drops_the_roles(config: Config) -> None:
    # roles is ours; domyn-inspect does not know the key
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/hle", "roles": ["grader"]}]
    assert _task_config(config)["tasks"] == [{"task": "inspect_evals/hle"}]


def test_build_command_requires_custom_tasks(config: Config) -> None:
    with pytest.raises(ValueError, match="custom_tasks"):
        InspectRunDriver(config).build_command()


@pytest.mark.parametrize(
    ("suite_max_samples", "max_samples", "expected"),
    [(None, 0, None), (None, 50, "50"), (1000, 50, "1000"), (0, 50, None), (-1, 50, None)],
)
def test_build_command_limit_prefers_the_suite_max_samples(
    config: Config, suite_max_samples: int | None, max_samples: int, expected: str | None
) -> None:
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/math"}]
    config.suite.inspect.max_samples = suite_max_samples
    config.general.max_samples = max_samples
    args = InspectRunDriver(config).build_command()
    assert (args[args.index("--limit") + 1] if "--limit" in args else None) == expected


def test_build_command_passes_the_entry_config_and_the_task_config_it_writes(config: Config) -> None:
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/math"}]
    config.suite.inspect.task = "math"
    driver = InspectRunDriver(config)
    args = driver.build_command()
    model = Path(args[args.index("--model") + 1])
    assert model == Path(driver.output_dir, "config_math.toml")
    assert tomllib.loads(model.read_text())["inspect"]["task"] == "math"
    assert Path(args[args.index("--task") + 1]).is_file()


def test_an_entrys_config_survives_the_later_entries_of_the_run(config: Config) -> None:
    # A submitted job reads its config when it starts, after every entry has been written.
    entries = [("math", 20), ("long_context", 1)]
    commands = []
    for task, max_tasks in entries:
        entry = copy.deepcopy(config)
        entry.suite.inspect.custom_tasks = [{"task": f"inspect_evals/{task}"}]
        entry.suite.inspect.task = task
        entry.suite.inspect.max_tasks = max_tasks
        commands.append(InspectRunDriver(entry).build_command())
    for (task, max_tasks), args in zip(entries, commands, strict=True):
        saved = tomllib.loads(Path(args[args.index("--model") + 1]).read_text())["inspect"]
        assert (saved["task"], saved["max_tasks"]) == (task, max_tasks)


def _module_file(cwd: Path, module: str) -> Path:
    """The file ``python -m module`` runs from ``cwd``."""
    path = cwd.joinpath(*module.split("."))
    return path / "__main__.py" if path.is_dir() else path.with_suffix(".py")


def test_commands_run_modules_of_the_suite_checkout(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_commands(monkeypatch)
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/gsm8k"}]
    driver = InspectRunDriver(config)
    if not (driver.command_cwd / "pyproject.toml").is_file():
        pytest.skip("suites/domyn-inspect is not checked out")
    driver.setup()
    run = driver.build_command()
    assert run[1:3] == ["-m", "domyn_inspect"]
    for args in (calls[1], run):  # the prefetch, then the run
        assert args[1] == "-m"
        assert _module_file(driver.command_cwd, args[2]).is_file(), args[2]


def _stub_commands(monkeypatch: pytest.MonkeyPatch, *returncodes: int) -> list[list[str]]:
    """Record the commands the driver runs; the n-th returns ``returncodes[n]``, or 0 past their end."""
    calls = []

    def run_command(self: InspectRunDriver, args: list[str], **kwargs: object) -> int:  # noqa: ARG001
        calls.append(args)
        return returncodes[len(calls) - 1] if len(calls) <= len(returncodes) else 0

    monkeypatch.setattr(InspectRunDriver, "_run_command", run_command)
    return calls


def test_setup_installs_then_prefetches_the_task_config_build_command_passes(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_commands(monkeypatch)
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/gsm8k"}]
    driver = InspectRunDriver(config)
    driver.setup()
    install, prefetch = calls  # no prefetch of every dataset besides the run's tasks
    assert install == ["uv", "sync", "--inexact"]
    args = driver.build_command()
    assert prefetch[prefetch.index("--tasks") + 1] == args[args.index("--task") + 1]


def test_setup_aborts_when_the_install_fails(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_commands(monkeypatch, 1)
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/gsm8k"}]
    with pytest.raises(RuntimeError, match="uv sync failed"):
        InspectRunDriver(config).setup()
    assert calls == [["uv", "sync", "--inexact"]]  # no prefetch after a failed install


def test_setup_aborts_when_task_prefetch_fails(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_commands(monkeypatch, 0, 1)
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/gsm8k"}]
    with pytest.raises(RuntimeError, match="auto_setup"):
        InspectRunDriver(config).setup()


def test_build_command_runs_no_setup(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_commands(monkeypatch)
    config.general.auto_setup = True  # acting on it is the caller's job
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/gsm8k"}]
    InspectRunDriver(config).build_command()
    assert calls == []


@pytest.fixture
def task_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A local task package folder, named relative to the working directory as a recipe would."""
    (tmp_path / "my-tasks").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path / "my-tasks"


def test_setup_installs_the_task_packages_editable_without_dependencies(
    config: Config, monkeypatch: pytest.MonkeyPatch, task_package: Path
) -> None:
    calls = _stub_commands(monkeypatch)
    config.suite.inspect.custom_tasks = [{"task": "my_tasks/a"}]
    config.suite.inspect.task_packages = [task_package.name]
    driver = InspectRunDriver(config)
    driver.setup()
    sync, install, prefetch = calls
    assert sync == ["uv", "sync", "--inexact"]
    assert install[:3] == ["uv", "pip", "install"]
    assert install[install.index("--python") + 1] == str(driver.python)
    assert "--no-deps" in install
    # absolute, as the commands run in the suite's folder
    assert install[install.index("--editable") + 1] == str(task_package)
    assert "domyn_inspect.prefetch.prefetch_datasets" in prefetch


def test_setup_rejects_a_missing_task_package_before_installing(
    config: Config, monkeypatch: pytest.MonkeyPatch, task_package: Path
) -> None:
    calls = _stub_commands(monkeypatch)

    monkeypatch.setenv("HOME", str(task_package.parent))
    config.suite.inspect.custom_tasks = [{"task": "my_tasks/a"}]

    config.suite.inspect.task_packages = [f"~/{task_package.name}"]
    InspectRunDriver(config).setup()
    _, install, _ = calls
    # If not expanded, it would resolved to <tmp_path>/~/my-tasks, which does not exist, so setup would raise.
    assert install[install.index("--editable") + 1] == str(task_package)

    calls.clear()
    config.suite.inspect.task_packages = ["no-such-tasks"]
    with pytest.raises(ValueError, match="no-such-tasks"):
        InspectRunDriver(config).setup()
    assert calls == []  # nothing synced or installed


def test_later_entries_only_add_to_the_environment(
    config: Config, monkeypatch: pytest.MonkeyPatch, task_package: Path
) -> None:
    # An earlier entry's job may already run in the environment: no sync, which would remove its task packages,
    # and no reinstall of a package it may be loading.
    calls = _stub_commands(monkeypatch)
    (task_package.parent / "other-tasks").mkdir()
    config.suite.inspect.custom_tasks = [{"task": "my_tasks/a"}]
    config.suite.inspect.task_packages = [task_package.name]
    InspectRunDriver(copy.deepcopy(config)).setup()
    calls.clear()

    other_package = task_package.parent / "other-tasks"
    config.suite.inspect.task_packages = [task_package.name, other_package.name]
    driver = InspectRunDriver(config)
    driver.setup()

    assert ["uv", "sync", "--inexact"] not in calls
    install, prefetch = calls
    # only the package not installed yet
    assert install == [
        "uv",
        "pip",
        "install",
        "--python",
        str(driver.python),
        "--no-deps",
        "--editable",
        str(other_package),
    ]
    assert "domyn_inspect.prefetch.prefetch_datasets" in prefetch
    assert InspectRunDriver._installed == {str(task_package), str(other_package)}


@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "pyproject changed since"])
def test_a_package_another_run_installed_from_its_folder_is_reinstalled_only_if_changed(
    config: Config, monkeypatch: pytest.MonkeyPatch, task_package: Path, changed: bool
) -> None:
    # Another domyn-eval process installed it: uv would uninstall it before installing it again, under that run.
    calls = _stub_commands(monkeypatch)
    other_package = task_package.parent / "other-tasks"
    other_package.mkdir()
    pyproject = task_package / "pyproject.toml"
    pyproject.write_text("")
    config.suite.inspect.custom_tasks = [{"task": "my_tasks/a"}]
    config.suite.inspect.task_packages = [task_package.name, other_package.name]
    driver = InspectRunDriver(config)
    driver.python = task_package.parent / "venv" / "bin" / "python"
    record = driver.python.parent.parent / "lib" / "python3.12" / "site-packages" / "my_tasks-0.dist-info"
    record.mkdir(parents=True)
    url = {"url": task_package.as_uri(), "dir_info": {"editable": True}}
    (record / "direct_url.json").write_text(json.dumps(url))
    installed_at = (record / "direct_url.json").stat().st_mtime
    edited_at = installed_at + 60 if changed else installed_at - 60
    os.utime(pyproject, (edited_at, edited_at))

    driver.setup()

    sync, install, _ = calls
    assert sync == ["uv", "sync", "--inexact"]
    expected = [str(task_package), str(other_package)] if changed else [str(other_package)]
    assert [install[i + 1] for i, arg in enumerate(install) if arg == "--editable"] == expected


@pytest.mark.parametrize(
    ("skip_install", "installs"), [("1", False), ("true", False), ("", True), ("0", True), ("false", True)]
)
def test_task_packages_are_installed_unless_skip_task_packages_install_is_set(
    config: Config, monkeypatch: pytest.MonkeyPatch, task_package: Path, skip_install: str, installs: bool
) -> None:
    # set e.g. in a container image with the task packages installed: the sync and the prefetch still run
    monkeypatch.setenv("INSPECT_SKIP_TASK_PACKAGES_INSTALL", skip_install)
    calls = _stub_commands(monkeypatch)
    config.suite.inspect.custom_tasks = [{"task": "my_tasks/a"}]
    config.suite.inspect.task_packages = [task_package.name]

    InspectRunDriver(config).setup()

    assert calls[0] == ["uv", "sync", "--inexact"]
    assert "domyn_inspect.prefetch.prefetch_datasets" in calls[-1]
    assert any(call[:3] == ["uv", "pip", "install"] for call in calls) == installs


@pytest.mark.parametrize(("skip_install", "raises"), [("1", False), ("", True)])
def test_a_missing_task_package_folder_raises_only_when_installing(
    config: Config, monkeypatch: pytest.MonkeyPatch, task_package: Path, skip_install: str, raises: bool
) -> None:
    # a container image may have the packages installed without their sources
    monkeypatch.setenv("INSPECT_SKIP_TASK_PACKAGES_INSTALL", skip_install)
    calls = _stub_commands(monkeypatch)
    config.suite.inspect.custom_tasks = [{"task": "my_tasks/a"}]
    config.suite.inspect.task_packages = [str(task_package.parent / "missing")]

    if raises:
        with pytest.raises(ValueError, match="no such folder"):
            InspectRunDriver(config).setup()
    else:
        InspectRunDriver(config).setup()
        assert "domyn_inspect.prefetch.prefetch_datasets" in calls[-1]


def test_only_one_process_at_a_time_checks_and_installs(
    config: Config, monkeypatch: pytest.MonkeyPatch, task_package: Path
) -> None:
    # Two runs that both found the package missing would otherwise both install it, the second under the first.
    calls = _stub_commands(monkeypatch)
    config.suite.inspect.custom_tasks = [{"task": "my_tasks/a"}]
    config.suite.inspect.task_packages = [task_package.name]
    driver = InspectRunDriver(config)
    driver.python = task_package.parent / "venv" / "bin" / "python"
    driver.python.parent.mkdir(parents=True)
    with (task_package.parent / "venv" / ".domyn-eval-install.lock").open("w") as other_run:
        fcntl.flock(other_run, fcntl.LOCK_EX)
        setup = threading.Thread(target=driver.setup)
        setup.start()
        setup.join(0.5)
        # waiting for the lock, however far it got meanwhile: no install yet
        assert ["uv", "pip", "install"] not in [c[:3] for c in calls]
    setup.join(5)

    assert not setup.is_alive()
    assert [c[:3] for c in calls[:2]] == [["uv", "sync", "--inexact"], ["uv", "pip", "install"]]


def test_later_entries_skip_the_sync_even_with_nothing_to_install(
    config: Config, monkeypatch: pytest.MonkeyPatch, task_package: Path
) -> None:
    # The first entry installs nothing: no task_packages, then one another run already installed.
    calls = _stub_commands(monkeypatch)
    config.suite.inspect.custom_tasks = [{"task": "my_tasks/a"}]
    InspectRunDriver(copy.deepcopy(config)).setup()
    config.suite.inspect.task_packages = [task_package.name]
    monkeypatch.setattr("domyn_eval.drivers.run.inspect._current_editables", lambda _: {str(task_package)})
    InspectRunDriver(config).setup()

    assert [c[:3] for c in calls].count(["uv", "sync", "--inexact"]) == 1


def test_a_record_removed_while_scanning_is_skipped(tmp_path: Path) -> None:
    site_packages = tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
    (site_packages / "gone-0.dist-info").mkdir(parents=True)
    (site_packages / "gone-0.dist-info" / "direct_url.json").symlink_to(tmp_path / "removed")  # as uv removed it

    assert _current_editables(tmp_path / "venv" / "bin" / "python") == set()


_TASK_PACKAGE_FILES = {
    "pyproject.toml": """\
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "my-tasks"
version = "0.0.0"

[project.entry-points.inspect_ai]
my_tasks = "my_tasks._registry"
""",
    "my_tasks/__init__.py": "",
    "my_tasks/_registry.py": "from my_tasks.a import a  # noqa: F401\n",
    "my_tasks/a.py": """\
from inspect_ai import Task, task
from inspect_ai.dataset import Sample


@task
def a() -> Task:
    return Task(dataset=[Sample(input="1 + 1?", target="2")])
""",
}


def test_installed_task_package_registers_its_tasks_with_inspect(
    config: Config, monkeypatch: pytest.MonkeyPatch, task_package: Path
) -> None:
    # task_package moved the working directory, which relative suite paths resolve from
    monkeypatch.setenv("SUITES_BASE_DIR", str(Path(__file__).parents[3]))
    driver = InspectRunDriver(config)
    suite_python = driver.python
    if not suite_python.is_file():
        pytest.skip("suites/domyn-inspect has no environment")
    for name, text in _TASK_PACKAGE_FILES.items():
        (task_package / name).parent.mkdir(parents=True, exist_ok=True)
        (task_package / name).write_text(text)
    # A throwaway venv that sees the suite's packages, so the install leaves the suite's own environment untouched.
    venv = task_package.parent / "venv"
    subprocess.run(["uv", "venv", "--quiet", "--python", str(suite_python), str(venv)], check=True)
    [suite_site] = suite_python.parents[1].glob("lib/python*/site-packages")
    [venv_site] = venv.glob("lib/python*/site-packages")
    (venv_site / "suite.pth").write_text(f"{suite_site}\n")
    driver.python = venv / "bin" / "python"
    config.suite.inspect.custom_tasks = [{"task": "my_tasks/a"}]
    config.suite.inspect.task_packages = [task_package.name]

    # setup's install runs for real; the sync and the prefetch would act on the suite's own environment
    def run_command(self: InspectRunDriver, args: list[str], *, cwd: Path | None = None, **kwargs: object) -> int:  # noqa: ARG001
        return subprocess.run(args, cwd=cwd, check=False).returncode if args[:3] == ["uv", "pip", "install"] else 0

    monkeypatch.setattr(InspectRunDriver, "_run_command", run_command)
    driver.setup()

    lookup = (
        "from inspect_ai._util.registry import registry_info, registry_lookup\n"
        "print(registry_info(registry_lookup('task', 'my_tasks/a')).name)"
    )
    found = subprocess.run([driver.python, "-c", lookup], capture_output=True, text=True, cwd=task_package.parent)
    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == "my_tasks/a"


@pytest.mark.parametrize("task_packages", [[], ["my-tasks"]])
def test_build_command_runs_domyn_inspect_directly(config: Config, task_packages: list[str]) -> None:
    # the job never installs: setup did
    config.suite.inspect.custom_tasks = [{"task": "inspect_evals/gsm8k"}]
    config.suite.inspect.task_packages = task_packages
    assert InspectRunDriver(config).build_command()[1:3] == ["-m", "domyn_inspect"]
