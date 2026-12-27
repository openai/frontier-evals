import asyncio
import json

import dill

from nanoeval.json_recorder import JsonRecorder
from nanoeval.library_config import get_library_config, set_library_config
from nanoeval.recorder import get_recorder, set_default_recorder
from nanoeval.recorder_protocol import BasicRunSpec
from paperbench.nano.logging import PaperBenchLibraryConfig


def test_paperbench_recorder_context_sets_attempt_group_id(tmp_path) -> None:
    recorder = JsonRecorder(
        run_spec=BasicRunSpec(run_id="run", run_set_id="run-set"),
        filename=tmp_path / "results.jsonl",
    )
    config = PaperBenchLibraryConfig()

    assert recorder.current_sample_id() is None
    assert recorder.current_group_id() is None

    with config.set_recorder_context(recorder, sample_id="paper-run", group_id="2.3"):
        assert recorder.current_sample_id() == "paper-run"
        assert recorder.current_group_id() == "2.3"

    assert recorder.current_sample_id() is None
    assert recorder.current_group_id() is None


def test_overlapping_papers_keep_their_attempt_ids(tmp_path) -> None:
    path = tmp_path / "results.jsonl"
    recorder = JsonRecorder(
        run_spec=BasicRunSpec(run_id="run", run_set_id="run-set"),
        filename=path,
    )

    # nanoeval stores the recorder in SQLite before dispatching any tasks.
    recorder = dill.loads(dill.dumps(recorder))

    async def overlap() -> None:
        entered = asyncio.Event()
        resume = asyncio.Event()

        async def second_paper() -> None:
            with set_default_recorder(recorder, "paper-b", "1.0"):
                entered.set()
                await resume.wait()
                get_recorder().record_extra({"run_id": "paper-b"})

        with set_default_recorder(recorder, "paper-a", "0.0"):
            task = asyncio.create_task(second_paper())
            await entered.wait()
            get_recorder().record_extra({"run_id": "paper-a"})
            resume.set()
            await task
            assert get_recorder().current_group_id() == "0.0"

    async def run() -> None:
        await asyncio.wait_for(overlap(), timeout=5)

    previous = get_library_config()
    try:
        set_library_config(PaperBenchLibraryConfig())
        asyncio.run(run())
    finally:
        set_library_config(previous)

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["record_type"] for row in rows] == ["run_started", "extra", "extra"]
    assert [(row["data"]["run_id"], row["sample_id"], row["group_id"]) for row in rows[1:]] == [
        ("paper-a", "paper-a", "0.0"),
        ("paper-b", "paper-b", "1.0"),
    ]
