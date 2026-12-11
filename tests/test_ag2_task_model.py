"""Offline coverage for the AG2 multi-agent task's default model."""

import json

import httpx
import pytest

pytest.importorskip("autogen")

from multi_agents.ag2.agents.editor import EditorAgent
from multi_agents.ag2.agents.orchestrator import ChiefEditorAgent
from multi_agents.ag2 import main as ag2_main


@pytest.fixture(autouse=True)
def clean_model_environment(monkeypatch):
    for name in (
        "CONFIG_PATH", "SMART_LLM", "STRATEGIC_LLM", "LLM_PROVIDER",
        "LLM_KWARGS", "OPENAI_BASE_URL", "OPENAI_API_BASE",
        "REASONING_EFFORT", "SMART_TOKEN_LIMIT",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, "gpt-6-luna"),
        ({"OPENAI_BASE_URL": "https://api.openai.com/v1/"}, "gpt-6-luna"),
        ({"OPENAI_BASE_URL": "https://gateway.example/v1"}, "gpt-4o"),
        ({"OPENAI_API_BASE": "https://gateway.example/v1"}, "gpt-4o"),
        ({"SMART_LLM": "ollama:llama3.2"}, "gpt-4o"),
        ({"LLM_KWARGS": '{"base_url": "https://gateway.example/v1"}'}, "gpt-4o"),
        ({"STRATEGIC_LLM": "openai:gpt-4o"}, "gpt-4o"),
    ],
)
def test_open_task_default_preserves_other_routes(monkeypatch, overrides, expected):
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    assert ag2_main.open_task()["model"] == expected


def test_open_task_keeps_a_model_pinned_in_the_json(monkeypatch, tmp_path):
    monkeypatch.setattr(ag2_main, "__file__", str(tmp_path / "main.py"))
    (tmp_path / "task.json").write_text('{"model": "gpt-4o"}', encoding="utf-8")
    assert ag2_main.open_task()["model"] == "gpt-4o"


@pytest.mark.asyncio
async def test_native_default_reaches_editor_openai_request(monkeypatch):
    from langchain_openai import ChatOpenAI

    seen = []

    def reply(request):
        body = json.loads(request.content)
        seen.append(body)
        assert str(request.url) == "https://api.openai.com/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "id": "offline-completion",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '{"title":"Offline","date":"2030-01-01","sections":["One"]}',
                        },
                        "finish_reason": "stop",
                    },
                ],
            },
        )

    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        def openai_client(**kwargs):
            return ChatOpenAI(
                http_async_client=client, max_retries=0, **kwargs
            )

        monkeypatch.setattr("langchain_openai.ChatOpenAI", openai_client)
        task = ag2_main.open_task()
        plan = await EditorAgent().plan_research({"task": task, "initial_research": "test"})

    assert plan["sections"] == ["One"]
    assert len(seen) == 1
    assert seen[0]["model"] == "gpt-6-luna"
    assert "temperature" not in seen[0]
    assert seen[0]["max_completion_tokens"] == 12000

    agent = ChiefEditorAgent.__new__(ChiefEditorAgent)
    agent.task = task
    assert agent._llm_config() == {
        "config_list": [{"model": "gpt-6-luna", "api_type": "openai"}]
    }
