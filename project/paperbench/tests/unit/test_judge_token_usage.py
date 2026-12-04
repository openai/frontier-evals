from pathlib import Path

import pytest
import tiktoken
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionMessage
from preparedness_turn_completer.oai_completions_turn_completer import (
    OpenAICompletionsTurnCompleter,
)
from preparedness_turn_completer.turn_completer import TurnCompleter

from paperbench.judge.constants import FILE_RANKING_PROMPT
from paperbench.judge.simple import SimpleJudge
from paperbench.judge.token_usage import get_total_token_usage
from paperbench.rubric.tasks import TaskNode


class CodePointTokenizer:
    def encode(self, text: str, *, disallowed_special: tuple[str, ...]) -> list[int]:
        return list(map(ord, text))

    def decode(self, tokens: list[int]) -> str:
        return "".join(map(chr, tokens))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("valid_parser_reply", "metered_ranking"), [(True, True), (False, True), (True, False)]
)
async def test_reports_usage_from_every_judge_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, valid_parser_reply: bool, metered_ranking: bool
) -> None:
    submission = tmp_path / "submission"
    submission.mkdir()
    (submission / "answer.txt").write_text("Submission content", encoding="utf-8")
    paper = tmp_path / "paper.md"
    paper.write_text("Paper content", encoding="utf-8")
    task = TaskNode(
        id="task", requirements="Review the answer.", weight=1, task_category="Code Development"
    )

    monkeypatch.setattr(tiktoken, "get_encoding", lambda _: CodePointTokenizer())
    judge = SimpleJudge(
        paper_path=paper,
        rubric=task,
        addendum=None,
        judge_addendum=None,
        submission_dir=submission,
        paper_md=paper,
        completer_config=OpenAICompletionsTurnCompleter.Config(model="gpt-4o"),
        int_completer_config=OpenAICompletionsTurnCompleter.Config(model="gpt-4o-mini"),
    )

    async def complete(
        completer: OpenAICompletionsTurnCompleter, conversation: TurnCompleter.RuntimeConversation
    ) -> OpenAICompletionsTurnCompleter.Completion:
        if conversation[0]["content"] == FILE_RANKING_PROMPT:
            text, input_tokens, output_tokens = "answer.txt", 10, 2
            metered = metered_ranking
        elif completer is judge.completer:
            text, input_tokens, output_tokens = "Grading result.", 20, 4
            metered = True
        else:
            text = (
                '{"valid_score":true,"score":1,"explanation":"ok"}'
                if valid_parser_reply
                else "not JSON"
            )
            input_tokens, output_tokens = 3, 1
            metered = True
        counts = (
            CompletionUsage(
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            )
            if metered
            else None
        )
        return OpenAICompletionsTurnCompleter.Completion(
            input_conversation=conversation,
            output_messages=[ChatCompletionMessage(role="assistant", content=text)],
            usage=counts,
        )

    monkeypatch.setattr(OpenAICompletionsTurnCompleter, "async_completion", complete)
    graded = await judge.judge()

    assert graded.valid_score is valid_parser_reply
    assert graded.score == float(valid_parser_reply)
    assert get_total_token_usage(graded).to_dict() == {
        "gpt-4o": {"in": 30 if metered_ranking else 20, "out": 6 if metered_ranking else 4},
        "gpt-4o-mini": {"in": 3, "out": 1},
    }
