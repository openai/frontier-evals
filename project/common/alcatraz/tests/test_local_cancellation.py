import asyncio
import threading
from contextlib import contextmanager
from typing import Any, Iterator
from unittest.mock import MagicMock, patch

import pytest

from alcatraz.clusters.local import BaseAlcatrazCluster


class _DummyCluster(BaseAlcatrazCluster):
    def __init__(self, start_coro: Any) -> None:
        super().__init__(main_image="dummy", side_images=[], pull_from_registry=False)
        self._start_coro = start_coro

    async def _get_docker_client(self) -> Any:
        return MagicMock()

    def serialize(self) -> Any:
        return MagicMock()

    async def _start(self) -> None:
        self.container_group_name = "alcatraz-test-group"
        await self._start_coro(self)


@pytest.mark.asyncio
async def test_aenter_cleans_up_exit_stack_on_cancellation() -> None:
    started = asyncio.Event()
    cleanup_called = False

    async def _start_then_block(cluster: _DummyCluster) -> None:
        async def _cleanup() -> None:
            nonlocal cleanup_called
            cleanup_called = True

        cluster._exit_stack.push_async_callback(_cleanup)
        started.set()
        await asyncio.sleep(60)

    cluster = _DummyCluster(_start_then_block)

    async def _enter() -> None:
        async with cluster:
            pass

    task = asyncio.create_task(_enter())
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert cleanup_called


@pytest.mark.asyncio
async def test_aenter_finishes_cleanup_under_secondary_cancellation() -> None:
    started = asyncio.Event()
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_finished = False

    async def _start_then_block(cluster: _DummyCluster) -> None:
        async def _slow_cleanup() -> None:
            nonlocal cleanup_finished
            cleanup_started.set()
            await release_cleanup.wait()
            cleanup_finished = True

        cluster._exit_stack.push_async_callback(_slow_cleanup)
        started.set()
        await asyncio.sleep(60)

    cluster = _DummyCluster(_start_then_block)

    async def _enter() -> None:
        async with cluster:
            pass

    task = asyncio.create_task(_enter())
    await asyncio.wait_for(started.wait(), timeout=2.0)
    task.cancel()
    await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)

    # Deliver a second cancellation while __aexit__ cleanup is still running
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()

    release_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cleanup_finished


@pytest.mark.asyncio
async def test_create_container_releases_port_leases_on_cancellation() -> None:
    lease_events: list[str] = []
    run_started = threading.Event()
    release_run = threading.Event()

    @contextmanager
    def _fake_allocate_port() -> Iterator[int]:
        lease_events.append("enter")
        try:
            yield 12345
        finally:
            lease_events.append("exit")

    def _blocking_run(**_kwargs: Any) -> MagicMock:
        run_started.set()
        release_run.wait(timeout=5)
        return MagicMock(name="dummy-ctr")

    cluster = _DummyCluster(lambda _c: asyncio.sleep(0))
    docker_client = MagicMock()
    docker_client.containers.run.side_effect = _blocking_run
    cluster.docker_client = docker_client

    with patch("alcatraz.clusters.local._allocate_port", side_effect=_fake_allocate_port):
        task = asyncio.create_task(cluster._create_container(container_ports=[8000], image="dummy"))
        while not run_started.is_set():
            await asyncio.sleep(0.01)

        task.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release_run.set()

    assert lease_events == ["enter", "exit"]
