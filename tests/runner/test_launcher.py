"""The run.sh launcher: argument handling before any setup, mode dispatch and dependency installation, with shell
stand-ins for uv, the installer and the interpreter."""
import os
import shutil
import subprocess

import pytest

from experiments import runner

ROOT = runner.ROOT

STUB_PYTHON = """#!/usr/bin/env bash
echo "python $*" >> calls.log
"""
STUB_UV = """#!/usr/bin/env bash
echo "uv $*" >> calls.log
venv="${@: -1}"
mkdir -p "$venv/bin" "$venv/Scripts"
cp "$(dirname "$0")/python3" "$venv/bin/python"
cp "$(dirname "$0")/python3" "$venv/Scripts/python.exe"
"""
STUB_INSTALL = """#!/usr/bin/env bash
echo "install $*" >> calls.log
[ ! -e install-fails ]
"""
RUNNER_CALL = "python -m experiments.runner rescore"
CREATE = "uv venv --python 3.12 --seed .venv"
# run.sh uses the Windows layout of .venv under Git Bash and the POSIX layout elsewhere.
VENV_PYTHON = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
INSTALL = f"install {VENV_PYTHON} requirements.txt"


def _bash():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available")
    return bash


STUB_UNAME = """#!/usr/bin/env bash
[ "$1" = -sm ] && { cat uname-sm 2>/dev/null || echo "MINGW64_NT x86_64"; }
"""


def _launcher(tmp_path):
    """A copy of run.sh beside stand-ins for uv, the installer and the interpreter, and a function that runs it and
    returns (exit status, the stand-in calls it made); the function's stderr attribute holds the last run's stderr."""
    shutil.copyfile(ROOT / "run.sh", tmp_path / "run.sh")
    (tmp_path / "deps").mkdir()
    (tmp_path / "deps" / "install.sh").write_text(STUB_INSTALL, newline="\n")
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "python3").write_text(STUB_PYTHON, newline="\n")
    (tools / "python3").chmod(0o755)
    (tools / "uv").write_text(STUB_UV, newline="\n")
    (tools / "uv").chmod(0o755)
    (tools / "uname").write_text(STUB_UNAME, newline="\n")
    (tools / "uname").chmod(0o755)
    bash = _bash()
    # The launcher's own settings are left out of the inherited environment so a developer's exports cannot leak in.
    inherited = {k: v for k, v in os.environ.items() if k not in ("REQUIREMENTS", "TORCH_INDEX_URL")}
    env = {**inherited, "PATH": subprocess.run([bash, "-c", 'cd tools && echo "$PWD:$PATH"'], cwd=tmp_path,
                                                capture_output=True, text=True, check=True).stdout.strip()}

    def run(*args, **extra_env):
        log = tmp_path / "calls.log"
        log.unlink(missing_ok=True)
        proc = subprocess.run([bash, "run.sh", *args], cwd=tmp_path, env={**env, **extra_env}, capture_output=True,
                              text=True, timeout=60)
        calls = log.read_text().splitlines() if log.exists() else []
        run.stderr = proc.stderr
        return proc.returncode, calls
    return run


def _run_alone(tmp_path, *args):
    shutil.copyfile(ROOT / "run.sh", tmp_path / "run.sh")
    return subprocess.run([_bash(), "run.sh", *args], cwd=tmp_path, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_both_help_aliases_print_the_usage_before_any_setup(tmp_path, flag):
    proc = _run_alone(tmp_path, flag)
    assert proc.returncode == 0, proc.stderr
    assert sorted(os.listdir(tmp_path)) == ["run.sh"]
    assert proc.stdout.startswith("Usage: ./run.sh")
    for mode in ("--rescore", "--retrain", "--compare", "--check-lsmc-selection", "--help"):
        assert f"./run.sh {mode}" in proc.stdout, mode


@pytest.mark.parametrize("args", [["--bogus"], ["--rescore", "--retrain"]], ids=["unknown", "conflicting"])
def test_an_unknown_option_or_two_modes_exit_2_before_any_setup(tmp_path, args):
    proc = _run_alone(tmp_path, *args)
    assert proc.returncode == 2, proc.stderr
    assert sorted(os.listdir(tmp_path)) == ["run.sh"]
    assert proc.stdout == "" and "--help" in proc.stderr


@pytest.mark.parametrize("mode", ["check-lsmc-selection", "compare"])
def test_the_selection_check_and_compare_options_start_the_runner_in_their_mode(tmp_path, mode):
    """The bare run, --rescore and --retrain are followed call by call in the installation tests below."""
    code, calls = _launcher(tmp_path)(f"--{mode}")
    assert code == 0
    assert calls[-1] == f"python -m experiments.runner {mode}"


def test_an_experiment_installs_on_first_use_and_later_runs_reuse_the_environment(tmp_path):
    run = _launcher(tmp_path)
    assert run("--rescore") == (0, [CREATE, INSTALL, RUNNER_CALL])
    assert run("--rescore") == (0, [RUNNER_CALL])
    assert run("--retrain") == (0, ["python -m experiments.runner retrain"])


def test_bare_setup_calls_the_installer_again(tmp_path):
    run = _launcher(tmp_path)
    assert run() == (0, [CREATE, INSTALL])
    assert run() == (0, [INSTALL])


@pytest.mark.parametrize("args", [["--rescore"], []], ids=["experiment", "setup"])
def test_a_failed_install_is_retried_before_the_runner_starts(tmp_path, args):
    """Neither a failed first installation nor a failed refresh of an installed environment is taken as installed,
    and the failure says how to retry with the file that was being installed."""
    run = _launcher(tmp_path)
    saved = tmp_path / ".venv" / ".requirements"
    (tmp_path / "install-fails").touch()
    assert run(*args) == (1, [CREATE, INSTALL])
    assert not saved.exists()
    assert "REQUIREMENTS=requirements.txt" in run.stderr and "TORCH_INDEX_URL" not in run.stderr
    index = "https://user:FAKE-TOKEN-123@example.invalid/simple"
    assert run(*args, REQUIREMENTS="requirements-lock.txt", TORCH_INDEX_URL=index) == (
        1, [f"install {VENV_PYTHON} requirements-lock.txt"])
    assert not saved.exists()
    assert "REQUIREMENTS=requirements-lock.txt" in run.stderr and "TORCH_INDEX_URL" in run.stderr
    assert "FAKE-TOKEN-123" not in run.stderr
    (tmp_path / "install-fails").unlink()
    assert run("--rescore") == (0, [INSTALL, RUNNER_CALL])
    assert saved.read_text() == "requirements.txt\n"
    (tmp_path / "install-fails").touch()
    assert run() == (1, [INSTALL])
    assert not saved.exists()
    assert run("--rescore") == (1, [INSTALL])
    (tmp_path / "install-fails").unlink()
    assert run("--rescore") == (0, [INSTALL, RUNNER_CALL])
    assert run("--rescore") == (0, [RUNNER_CALL])


def _on(tmp_path, system, machine):
    (tmp_path / "uname-sm").write_text(f"{system} {machine}\n")


@pytest.mark.parametrize("system, machine, want", [("Linux", "x86_64", "requirements-lock.txt"),
                                                   ("Linux", "aarch64", "requirements.txt"),
                                                   ("Darwin", "x86_64", "requirements.txt")])
def test_the_default_requirements_follow_the_platform_and_are_kept_for_later_runs(tmp_path, system, machine, want):
    """The tested lock on Linux x86_64 and requirements.txt elsewhere; a later run on the same .venv/ keeps the file
    it was set up with, so nothing is reinstalled."""
    run = _launcher(tmp_path)
    _on(tmp_path, system, machine)
    assert run() == (0, [CREATE, f"install {VENV_PYTHON} {want}"])
    _on(tmp_path, "Linux", "x86_64" if want != "requirements-lock.txt" else "aarch64")
    assert run("--rescore") == (0, [RUNNER_CALL])


def test_an_explicit_requirements_file_or_torch_index_overrides_the_lock(tmp_path):
    """On Linux x86_64 REQUIREMENTS is used as given, and TORCH_INDEX_URL on the first run selects requirements.txt so
    another PyTorch build can be installed; later runs without either keep that choice."""
    run = _launcher(tmp_path)
    _on(tmp_path, "Linux", "x86_64")
    assert run(TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124") == (0, [CREATE, INSTALL])
    assert run("--rescore") == (0, [RUNNER_CALL])
    assert run("--rescore", REQUIREMENTS="requirements-lock.txt") == (
        0, [f"install {VENV_PYTHON} requirements-lock.txt", RUNNER_CALL])
    assert run("--rescore", REQUIREMENTS="requirements-lock.txt") == (0, [RUNNER_CALL])
    assert run("--rescore") == (0, [RUNNER_CALL])
    assert run() == (0, [f"install {VENV_PYTHON} requirements-lock.txt"])


def test_a_torch_index_overrides_a_saved_lock_on_setup_only(tmp_path):
    """After a lock setup an experiment keeps the environment and says that TORCH_INDEX_URL was not used; a bare run
    with it switches to requirements.txt, whose torch pin can come from another index, instead of the saved lock and
    its CPU-tagged torch, and installs again when repeated; REQUIREMENTS still overrides both."""
    run = _launcher(tmp_path)
    _on(tmp_path, "Linux", "x86_64")
    index = "https://user:FAKE-TOKEN-123@example.invalid/simple"
    assert run() == (0, [CREATE, f"install {VENV_PYTHON} requirements-lock.txt"])
    assert run("--rescore", TORCH_INDEX_URL=index) == (0, [RUNNER_CALL])
    assert "TORCH_INDEX_URL is not used" in run.stderr and "FAKE-TOKEN-123" not in run.stderr
    assert run("--rescore", REQUIREMENTS="requirements-lock.txt", TORCH_INDEX_URL=index) == (0, [RUNNER_CALL])
    assert "TORCH_INDEX_URL is not used" in run.stderr and "FAKE-TOKEN-123" not in run.stderr
    assert (tmp_path / ".venv" / ".requirements").read_text() == "requirements-lock.txt\n"
    assert run(TORCH_INDEX_URL=index) == (0, [INSTALL])
    assert (tmp_path / ".venv" / ".requirements").read_text() == "requirements.txt\n"
    assert run("--rescore", TORCH_INDEX_URL=index) == (0, [RUNNER_CALL])
    assert run(TORCH_INDEX_URL=index) == (0, [INSTALL])
    assert run("--rescore") == (0, [RUNNER_CALL])
    assert run("--rescore", REQUIREMENTS="requirements-lock.txt", TORCH_INDEX_URL=index) == (
        0, [f"install {VENV_PYTHON} requirements-lock.txt", RUNNER_CALL])


def test_a_venv_without_an_interpreter_is_recreated(tmp_path):
    """An interrupted environment creation leaves .venv/ without its interpreter; the next run replaces it."""
    run = _launcher(tmp_path)
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / ".requirements").write_text("requirements.txt\n")
    assert run("--rescore") == (0, [CREATE, INSTALL, RUNNER_CALL])
    assert run("--rescore") == (0, [RUNNER_CALL])
