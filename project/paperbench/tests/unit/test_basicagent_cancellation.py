import asyncio
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from paperbench.nano.task import PBTask
from paperbench.solvers.basicagent.solver import BasicAgentSolver
from paperbench.solvers.basicagent.utils import cancel_async_task


def _make_stub_pb_task() -> PBTask:
    return cast(
        PBTask,
        SimpleNamespace(
            run_group_id="group-1",
            runs_dir="/tmp/runs",
            run_dir="/tmp/runs/run-1",
            run_id="run-1",
        ),
    )


@pytest.mark.asyncio
async def test_cancel_async_task_propagates_caller_cancellation_after_child_finishes() -> None:
    child_entered_cleanup = asyncio.Event()
    release_child_cleanup = asyncio.Event()
    child_cleanup_completed = False

    async def _child() -> None:
        nonlocal child_cleanup_completed
        try:
            await asyncio.sleep(60)
        finally:
            child_entered_cleanup.set()
            await release_child_cleanup.wait()
            child_cleanup_completed = True

    child_task = asyncio.create_task(_child())
    await asyncio.sleep(0)

    pb_task = _make_stub_pb_task()
    parent_task = asyncio.create_task(cancel_async_task(child_task, pb_task))
    await asyncio.wait_for(child_entered_cleanup.wait(), timeout=2.0)

    # Cancel the caller while the child task is still running its finally block.
    parent_task.cancel()
    await asyncio.sleep(0)
    assert not parent_task.done()
    assert not child_task.done()

    release_child_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await parent_task

    assert child_cleanup_completed
    assert child_task.done()
    assert child_task.cancelled()


@pytest.mark.asyncio
async def test_cancel_async_task_logs_child_exception_and_returns() -> None:
    async def _failing_child() -> None:
        try:
            await asyncio.sleep(60)
        finally:
            raise RuntimeError("cleanup boom")

    child_task = asyncio.create_task(_failing_child())
    await asyncio.sleep(0)

    pb_task = _make_stub_pb_task()
    # Should log the error rather than propagating RuntimeError
    await cancel_async_task(child_task, pb_task)
    assert child_task.done()


@pytest.mark.asyncio
async def test_execute_agent_reraises_cancelled_error_without_heavy_upload() -> None:
    agent_started = asyncio.Event()
    agent_cancelled = False
    light_cancelled = False

    async def _fake_light_loop() -> None:
        nonlocal light_cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            light_cancelled = True
            raise

    async def _fake_start_periodic_light_log_upload(**_kwargs: Any) -> asyncio.Task[None]:
        return asyncio.create_task(_fake_light_loop())

    async def _fake_execute_agent(self: BasicAgentSolver, **_kwargs: Any) -> int:
        nonlocal agent_cancelled
        agent_started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            agent_cancelled = True
            raise
        return 1

    upload_heavy_mock = AsyncMock()
    solver = BasicAgentSolver(time_limit=60)
    pb_task = _make_stub_pb_task()
    computer = MagicMock()

    with (
        patch(
            "paperbench.solvers.basicagent.solver.start_periodic_light_log_upload",
            side_effect=_fake_start_periodic_light_log_upload,
        ),
        patch.object(BasicAgentSolver, "_execute_agent", _fake_execute_agent),
        patch("paperbench.solvers.basicagent.solver.upload_heavy_logs", upload_heavy_mock),
    ):
        task = asyncio.create_task(
            solver._execute_agent_and_periodically_upload_logs(
                computer=computer,
                task=pb_task,
                prompt=[],
            )
        )
        await agent_started.wait()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    assert agent_cancelled
    assert light_cancelled
    upload_heavy_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_agent_cancels_both_children_under_secondary_cancellation() -> None:
    agent_started = asyncio.Event()
    agent_in_cleanup = asyncio.Event()
    release_agent_cleanup = asyncio.Event()
    agent_cleanup_done = False
    light_cancelled = False

    async def _fake_light_loop() -> None:
        nonlocal light_cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            light_cancelled = True
            raise

    async def _fake_start_periodic_light_log_upload(**_kwargs: Any) -> asyncio.Task[None]:
        return asyncio.create_task(_fake_light_loop())

    async def _fake_execute_agent(self: BasicAgentSolver, **_kwargs: Any) -> int:
        nonlocal agent_cleanup_done
        agent_started.set()
        try:
            await asyncio.sleep(60)
        finally:
            agent_in_cleanup.set()
            await release_agent_cleanup.wait()
            agent_cleanup_done = True
        return 1

    upload_heavy_mock = AsyncMock()
    solver = BasicAgentSolver(time_limit=60)
    pb_task = _make_stub_pb_task()
    computer = MagicMock()

    with (
        patch(
            "paperbench.solvers.basicagent.solver.start_periodic_light_log_upload",
            side_effect=_fake_start_periodic_light_log_upload,
        ),
        patch.object(BasicAgentSolver, "_execute_agent", _fake_execute_agent),
        patch("paperbench.solvers.basicagent.solver.upload_heavy_logs", upload_heavy_mock),
    ):
        task = asyncio.create_task(
            solver._execute_agent_and_periodically_upload_logs(
                computer=computer,
                task=pb_task,
                prompt=[],
            )
        )
        await asyncio.wait_for(agent_started.wait(), timeout=2.0)
        task.cancel()
        await asyncio.wait_for(agent_in_cleanup.wait(), timeout=2.0)

        # Second cancellation while cancelling agent_task in finally block
        task.cancel()
        await asyncio.sleep(0)
        release_agent_cleanup.set()

        with pytest.raises(asyncio.CancelledError):
            await task

    assert agent_cleanup_done
    assert light_cancelled
    upload_heavy_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_agent_timeout_still_uploads_heavy_logs() -> None:
    agent_cancelled = False
    light_cancelled = False

    async def _fake_light_loop() -> None:
        nonlocal light_cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            light_cancelled = True
            raise

    async def _fake_start_periodic_light_log_upload(**_kwargs: Any) -> asyncio.Task[None]:
        return asyncio.create_task(_fake_light_loop())

    async def _fake_execute_agent(self: BasicAgentSolver, **_kwargs: Any) -> int:
        nonlocal agent_cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            agent_cancelled = True
            raise
        return 1

    upload_heavy_mock = AsyncMock()
    solver = BasicAgentSolver(time_limit=0)
    pb_task = _make_stub_pb_task()
    computer = MagicMock()

    with (
        patch(
            "paperbench.solvers.basicagent.solver.start_periodic_light_log_upload",
            side_effect=_fake_start_periodic_light_log_upload,
        ),
        patch.object(BasicAgentSolver, "_execute_agent", _fake_execute_agent),
        patch("paperbench.solvers.basicagent.solver.upload_heavy_logs", upload_heavy_mock),
    ):
        await solver._execute_agent_and_periodically_upload_logs(
            computer=computer,
            task=pb_task,
            prompt=[],
        )

    assert agent_cancelled
    assert light_cancelled
    upload_heavy_mock.assert_awaited_once()
