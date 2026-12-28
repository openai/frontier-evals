from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from paperbench.judge.simple import SimpleJudge
from paperbench.rubric.tasks import TaskNode


@pytest.mark.parametrize("available", [-100, 1999, 2000, 2001])
async def test_file_budget_before_ranking(available: int) -> None:
    judge = SimpleJudge.__new__(SimpleJudge)
    judge.log_path = None
    judge.avail_context_lens = {"Code Execution": available}
    judge.tree_structures = {"Code Execution": "example.py"}
    judge.paper_md = ""
    judge.joined_addendum = ""
    rank = AsyncMock(return_value=Mock(output_messages=[Mock(content="example.py")]))
    judge.completer = Mock(async_completion=rank)
    task = TaskNode(id="t", requirements="Check the code", weight=1, task_category="Code Execution")
    judge.token_encoder = Mock(encode=lambda text, **kwargs: list(text), decode="".join)
    judge.computer = None
    judge.submission_dir = Path("submission")

    with patch("paperbench.judge.simple.read_file_content", return_value="x") as read:
        result = await judge._prepare_relevant_files(task)

    if available <= 2000:
        assert result == ""
        rank.assert_not_awaited()
        read.assert_not_awaited()
    else:
        rank.assert_awaited_once()
        read.assert_awaited_once()
