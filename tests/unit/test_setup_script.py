"""scripts/setup.sh builds the environment with Python 3.11 and with no other version."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SETUP_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "setup.sh"

# One program stands in for every tool on the PATH. It records how it was called. When asked
# for a virtual environment it creates one that holds only a copy of itself named pip.
STAND_IN = """import os
import shutil
import sys
from pathlib import Path

program, arguments = sys.argv[1], sys.argv[2:]
with open(os.environ["CALLS"], "a") as log:
    log.write(" ".join([Path(program).name, *arguments]) + "\\n")
if "venv" in arguments:
    pip = Path(arguments[-1]) / "bin" / "pip"
    pip.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(program, pip)
"""


def _program(path: Path, source: str) -> None:
    path.write_text(source)
    path.chmod(0o755)


@pytest.fixture
def run_setup(tmp_path):
    """Run the setup script on a PATH that holds only the named stand-in programs."""

    def run(*programs: str, broken: tuple[str, ...] = (), existing_env: str | None = None):
        # The folder name has a space on purpose: checkouts under "My Projects" are common.
        tools = tmp_path / "stand in"
        tools.mkdir()
        python = tools / "python"
        python.symlink_to(sys.executable)
        logic = tools / "stand_in.py"
        logic.write_text(STAND_IN)
        wrapper = (
            f'#!/bin/sh\nexec {shlex.quote(str(python))} {shlex.quote(str(logic))} "$0" "$@"\n'
        )
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for name in programs:
            _program(bin_dir / name, wrapper)
        for name in broken:
            _program(bin_dir / name, "#!/bin/sh\nexit 127\n")
        calls = tmp_path / "calls.log"
        calls.touch()
        venv = tmp_path / "venv"
        if existing_env == "gone":
            # An environment whose Python was uninstalled since: the link points at nothing.
            (venv / "bin").mkdir(parents=True)
            (venv / "bin" / "python").symlink_to(tmp_path / "removed" / "python3.14")
        elif existing_env is not None:
            # An environment from an earlier run. Its python only answers the version check.
            (venv / "bin").mkdir(parents=True)
            _program(venv / "bin" / "python", f"#!/bin/sh\nexit {int(existing_env != '3.11')}\n")
            _program(venv / "bin" / "pip", wrapper)
        completed = subprocess.run(
            [shutil.which("bash"), str(SETUP_SCRIPT), str(venv)],
            cwd=tmp_path,
            env={"PATH": str(bin_dir), "CALLS": str(calls)},
            capture_output=True,
            text=True,
            timeout=60,
        )
        return completed, calls.read_text().splitlines(), venv

    return run


def test_setup_builds_the_environment_with_python311(run_setup):
    completed, calls, venv = run_setup("python3", "python3.11", "uv")
    assert completed.returncode == 0, completed.stderr
    assert f"python3.11 -m venv {venv}" in calls
    assert not [call for call in calls if call.startswith(("uv ", "python3 "))]


@pytest.mark.parametrize(
    "broken", [(), ("python3.11",)], ids=["python3.11 missing", "python3.11 does not run"]
)
def test_setup_falls_back_to_uv_without_a_working_python311(run_setup, broken):
    completed, calls, venv = run_setup("python3", "uv", broken=broken)
    assert completed.returncode == 0, completed.stderr
    assert calls[0] == f"uv venv --seed --python 3.11 {venv}"


def test_setup_stops_when_only_another_python_is_installed(run_setup):
    completed, calls, venv = run_setup("python3")
    assert completed.returncode != 0
    assert "3.11" in completed.stderr
    assert calls == []
    assert not venv.exists()


def test_setup_installs_the_development_requirements(run_setup):
    _, calls, _ = run_setup("python3.11")
    assert "pip install -r requirements-dev.txt" in calls


@pytest.mark.parametrize("existing_env", ["3.14", "gone"])
def test_setup_stops_at_an_environment_without_a_working_python311(run_setup, existing_env):
    completed, calls, venv = run_setup("python3.11", "uv", existing_env=existing_env)
    assert completed.returncode != 0
    assert f"{venv} has no working Python 3.11" in completed.stderr
    assert not [call for call in calls if "venv" in call]


def test_setup_leaves_an_environment_with_python311_in_place_and_only_installs(run_setup):
    completed, calls, venv = run_setup("python3.11", "uv", existing_env="3.11")
    assert completed.returncode == 0, completed.stderr
    assert not [call for call in calls if "venv" in call]
    assert "pip install -r requirements-dev.txt" in calls
