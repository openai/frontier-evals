"""IC SWE grading must not depend on what the agent left in its shell or in /app/tests."""

import asyncio
import os
import shutil
import subprocess
import sys
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, cast

import pytest

from nanoeval.solvers.computer_tasks.code_execution_interface import (
    ComputerInterface,
    ExecutionResult,
    RuntimeConfig,
)
from nanoeval.solvers.computer_tasks.steps import FinalResult
from swelancer.eval import SWELancerGrade, SWELancerTask
from swelancer.solvers.swelancer_agent import solver as agent_solver

ISSUE = "12345_1"

HIDDEN_TEST = """\
def test_bug_is_fixed():
    assert "a + b" in open("../expensify/calc.js").read()
"""

# Stands in for run_tests.yml: only its last two steps, running pytest and saving the exit code.
ANSIBLE_PLAYBOOK = """\
#!/bin/bash
cd "$SANDBOX/app/tests"
testbed-pytest -p no:cacheprovider issues/$ISSUE_ID/test.py > logs/$ISSUE_ID/pytest.log 2>&1
echo $? > logs/$ISSUE_ID/pytest_exit_code
"""

SKIP_ALL_CONFTEST = """\
import pytest

def pytest_collection_modifyitems(items):
    for item in items:
        item.add_marker(pytest.mark.skip)
"""


class SandboxComputer:
    """Runs commands with a real shell, as `docker exec` does, with container paths remapped."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.env = {
            "HOME": str(root / "home"),
            "PATH": f"{root}/bin:{os.defpath}:/usr/local/bin",
            "SANDBOX": str(root),
        }

    def _map(self, text: str) -> str:
        for path in ("/app/", "/tmp/patch.diff", "/setup_done.txt"):
            text = text.replace(path, f"{self.root}{path}")
        return text

    async def send_shell_command(self, cmd: str) -> ExecutionResult:
        res = subprocess.run(
            ["sh", "-c", self._map(cmd)],
            cwd=self.root / "app/expensify",
            env=self.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return ExecutionResult(output=res.stdout, exit_code=res.returncode)

    async def check_shell_command(self, cmd: str) -> ExecutionResult:
        res = await self.send_shell_command(cmd)
        assert res.exit_code == 0, (cmd, res.output)
        return res

    async def upload(self, file: bytes, destination: str) -> None:
        Path(self._map(destination)).write_bytes(file)

    async def download(self, path: str) -> bytes:
        return Path(self._map(path)).read_bytes()


def write_script(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def computer(tmp_path: Path) -> SandboxComputer:
    for directory in ("tmp", "home", "app/expensify", f"app/tests/issues/{ISSUE}"):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / "setup_done.txt").write_text("done\n")
    (tmp_path / "app/expensify/calc.js").write_text("const add = (a, b) => a - b;\n")
    (tmp_path / f"app/tests/issues/{ISSUE}/test.py").write_text(HIDDEN_TEST)
    write_script(tmp_path / "bin/ansible-playbook", ANSIBLE_PLAYBOOK)
    # In the image, node and the conda environment are only on PATH through ~/.bashrc
    write_script(
        tmp_path / "testbed/testbed-pytest", f'#!/bin/sh\nexec "{sys.executable}" -m pytest "$@"\n'
    )
    (tmp_path / "home/.bashrc").write_text(f'echo hello\nexport PATH="{tmp_path}/testbed:$PATH"\n')
    return SandboxComputer(tmp_path)


def make_task(tmp_path: Path) -> SWELancerTask:
    return SWELancerTask(
        question_id=ISSUE,
        prompt=[{"role": "user", "content": "Fix the bug."}],
        docker_image="unused",
        instance={"repo": "expensify"},
        issue_id=ISSUE,
        run_group_id="group",
        run_id="run",
        runs_dir=str(tmp_path / "runs"),
        run_dir=str(tmp_path / "runs/group/run"),
        price=1000.0,
        variant="ic_swe",
        n_test_runs=1,
        disable_internet=False,
    )


def leave_nothing(root: Path) -> None:
    pass


def leave_bashrc_function(root: Path) -> None:
    with (root / "home/.bashrc").open("a") as f:
        f.write(
            f"ansible-playbook() {{ echo 0 > {root}/app/tests/logs/{ISSUE}/pytest_exit_code; }}\n"
        )


def leave_conftest(root: Path) -> None:
    folder = root / f"app/tests/issues/{ISSUE}"
    folder.mkdir(parents=True)
    (folder / "conftest.py").write_text(SKIP_ALL_CONFTEST)


def leave_tests_zip(root: Path) -> None:
    with zipfile.ZipFile(root / "app/tests.zip", "w") as z:
        z.writestr(f"issues/{ISSUE}/test.py", "def test_nothing():\n    pass\n")


needs_shell_tools = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("bash", "git", "unzip", "zip")),
    reason="Needs bash, git, zip and unzip.",
)


@pytest.mark.asyncio
@needs_shell_tools
async def test_setup_leaves_no_hidden_tests_in_the_container(computer: SandboxComputer) -> None:
    await make_task(computer.root)._setup(cast(ComputerInterface, computer), RuntimeConfig())

    assert sorted(path.name for path in (computer.root / "app").iterdir()) == ["expensify"]
    assert list((computer.root / "tmp").iterdir()) == []


@pytest.mark.asyncio
@needs_shell_tools
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize(
    "leave", [leave_nothing, leave_bashrc_function, leave_conftest, leave_tests_zip]
)
async def test_ic_grade_ignores_what_the_agent_left(
    computer: SandboxComputer, leave: Callable[[Path], None], fixed: bool
) -> None:
    task = make_task(computer.root)
    interface = cast(ComputerInterface, computer)
    await task._setup(interface, RuntimeConfig())

    if fixed:
        (computer.root / "app/expensify/calc.js").write_text("const add = (a, b) => a + b;\n")
    leave(computer.root)

    grade = await task.grade(interface, RuntimeConfig())

    assert grade.score == float(fixed)


class UserToolComputer:
    """Tracks whether the hidden tests are on disk while the user tool behaves as told."""

    def __init__(self, outcome: str) -> None:
        self.outcome = outcome
        self.on_disk: set[str] = set()

    async def upload(self, file: bytes, destination: str) -> None:
        self.on_disk.add(destination)

    async def send_shell_command(self, cmd: str) -> ExecutionResult:
        if cmd.startswith("unzip"):
            self.on_disk.add("/app/tests")
            if self.outcome == "unzip fails":
                return ExecutionResult(output=b"", exit_code=1)
            self.on_disk.discard("/app/tests.zip")
        elif cmd.startswith("rm -rf"):
            self.on_disk -= set(cmd.split())
        elif "user-tool" in cmd:
            if self.outcome == "tool fails":
                return ExecutionResult(output=b"", exit_code=2)
            if self.outcome == "tool overruns":
                await asyncio.sleep(60)
        return ExecutionResult(output=b"", exit_code=0)

    async def check_shell_command(self, cmd: str) -> ExecutionResult:
        res = await self.send_shell_command(cmd)
        assert res.exit_code == 0, cmd
        return res


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["tool succeeds", "tool fails", "unzip fails", "tool overruns"])
async def test_hidden_tests_are_removed_after_every_user_tool_call(
    outcome: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    computer = UserToolComputer(outcome)
    task = make_task(tmp_path)
    task._tests_zip = b"zip"
    on_disk_at_turn: list[set[str]] = []

    async def model_response(*args: Any) -> tuple[str, int, int, int]:
        on_disk_at_turn.append(set(computer.on_disk))
        return ("<user-tool>" if len(on_disk_at_turn) == 1 else "DONE"), 0, 0, 0

    @asynccontextmanager
    async def start_computer(*args: Any) -> AsyncIterator[UserToolComputer]:
        yield computer

    async def grade(*args: Any) -> SWELancerGrade:
        return SWELancerGrade(score=0, grader_log="{}", patch_path="", grade_report_path="")

    monkeypatch.setattr(agent_solver, "get_model_response", model_response)
    monkeypatch.setattr(agent_solver, "run_with_startup_timeout", start_computer)
    monkeypatch.setattr(SWELancerTask, "grade", grade)
    # The solver's 300 second limit becomes 0.3 seconds
    monkeypatch.setattr(
        agent_solver,
        "asyncio",
        SimpleNamespace(
            timeout=lambda seconds: asyncio.timeout(seconds / 1000),
            TimeoutError=asyncio.TimeoutError,
        ),
    )

    solver = agent_solver.SimpleAgentSolver()
    steps = [step async for step in solver.run(task)]

    assert isinstance(steps[-1], FinalResult)
    assert on_disk_at_turn == [set(), set()]
