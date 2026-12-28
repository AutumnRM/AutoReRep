import io
import json
from urllib.error import HTTPError

import httpx
from fastapi.testclient import TestClient
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

from autorerep import advisor, llm
from autorerep.knowledge import KnowledgeBase
from autorerep.local import Workspace
from autorerep.planning import ResearchInput, new_run
from autorerep.server import create_app


def test_resolve_endpoint_presets_and_custom():
    ds = llm.resolve_endpoint("deepseek-flash")
    assert (ds.provider, ds.protocol, ds.base_url) == (
        "deepseek",
        "openai_chat",
        llm.DEEPSEEK_BASE_URL,
    )

    oa = llm.resolve_endpoint("gpt-6.3-astra")
    assert (oa.provider, oa.protocol, oa.base_url) == (
        "openai",
        "openai_responses",
        llm.OPENAI_BASE_URL,
    )

    claude = llm.resolve_endpoint("claude-sonnet-4-5")
    assert (claude.provider, claude.protocol, claude.base_url) == (
        "custom",
        "anthropic_messages",
        llm.ANTHROPIC_BASE_URL,
    )

    gem = llm.resolve_endpoint("gemini-2.5-pro")
    assert (gem.provider, gem.protocol, gem.base_url) == (
        "custom",
        "google_gemini",
        llm.GEMINI_BASE_URL,
    )

    custom = llm.resolve_endpoint(
        "anthropic/claude-sonnet-4",
        provider="custom",
        protocol="openai_chat",
        base_url="https://openrouter.ai/api/v1/",
    )
    assert (custom.provider, custom.protocol, custom.base_url, custom.model) == (
        "custom",
        "openai_chat",
        "https://openrouter.ai/api/v1",
        "anthropic/claude-sonnet-4",
    )


def test_custom_openai_chat_omits_deepseek_thinking():
    seen = []

    def endpoint(req):
        body = json.loads(req.content)
        seen.append((str(req.url), body))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1200000,
                "model": "qwen3:32b",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "applicable": True,
                                    "interpretation": "ok",
                                    "hypotheses": [],
                                }
                            ),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(endpoint)) as http:
        client = advisor.model_client(
            "",
            "qwen3:32b",
            provider="custom",
            protocol="openai_chat",
            base_url="http://127.0.0.1:11434/v1",
            http_client=http,
        )
        run = new_run(ResearchInput(question="PCA", mode="auto"), "qwen3:32b")
        researcher = advisor.Advisor(None, "qwen3:32b", KnowledgeBase(), client)
        answer = researcher.ask(run, "explore", "test", {}, advisor.Exploration)
        assert answer is not None and answer.applicable
        assert seen[0][0] == "http://127.0.0.1:11434/v1/chat/completions"
        assert "thinking" not in seen[0][1]


def test_anthropic_messages_wire_tool_and_json():
    calls = []

    def endpoint(req):
        body = json.loads(req.content)
        calls.append((str(req.url), dict(req.headers), body))
        assert req.url.path == "/v1/messages"
        assert req.headers["x-api-key"] == "sk-ant-test"
        assert req.headers["anthropic-version"] == llm.ANTHROPIC_VERSION
        if "tools" in body:
            assert len(body["tools"]) == 2
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "read_method",
                            "input": {"method_id": "M-F03-006"},
                        }
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 25},
                },
            )
        assert "response_format" not in body
        assert any(
            block.get("type") == "tool_result" and "主成分" in block.get("content", "")
            for m in body["messages"]
            if m["role"] == "user"
            for block in m["content"]
        )
        payload = json.dumps(
            {"applicable": True, "interpretation": "Anthropic works", "hypotheses": []}
        )
        return httpx.Response(
            200,
            json={
                "id": "msg_2",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": f"```json\n{payload}\n```"}],
                "usage": {"input_tokens": 120, "output_tokens": 30},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(endpoint)) as http:
        client = advisor.model_client(
            "sk-ant-test",
            "claude-sonnet-4-5",
            provider="custom",
            protocol="anthropic_messages",
            base_url="https://api.anthropic.com",
            http_client=http,
        )
        run = new_run(ResearchInput(question="PCA 压缩", mode="auto"), "claude-sonnet-4-5")
        researcher = advisor.Advisor(None, "claude-sonnet-4-5", KnowledgeBase(), client)
        answer = researcher.ask(run, "explore", "test", {}, advisor.Exploration, tools=True)
        assert answer is not None and answer.applicable
        assert answer.interpretation == "Anthropic works"
        assert run["usage"] == {"requests": 2, "tokens": 275}


def test_anthropic_required_tool_choice_maps_to_any():
    seen = {}

    def endpoint(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "model": "claude-sonnet-4-5",
                "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "ping", "input": {"x": 1}}
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    @tool
    def ping(x: int) -> int:
        """Ping."""
        return x

    with httpx.Client(transport=httpx.MockTransport(endpoint)) as http:
        client = advisor.model_client(
            "sk-ant-test",
            "claude-sonnet-4-5",
            provider="custom",
            protocol="anthropic_messages",
            http_client=http,
        )
        msg = client.bind_tools([ping], tool_choice="required").invoke(
            [SystemMessage(content="sys"), HumanMessage(content="hi")]
        )
        assert seen["body"]["tool_choice"] == {"type": "any"}
        assert msg.tool_calls[0]["name"] == "ping"
        assert msg.tool_calls[0]["args"] == {"x": 1}


def test_google_gemini_wire_tool_and_json():
    def endpoint(req):
        body = json.loads(req.content)
        assert req.url.path == "/v1beta/models/gemini-2.5-pro:generateContent"
        assert req.headers["x-goog-api-key"] == "gem-secret"
        if "tools" in body:
            decls = body["tools"][0]["functionDeclarations"]
            assert len(decls) == 2
            return httpx.Response(
                200,
                json={
                    "modelVersion": "gemini-2.5-pro",
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "read_method",
                                            "args": {"method_id": "M-F03-006"},
                                        }
                                    }
                                ],
                            },
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 90,
                        "candidatesTokenCount": 20,
                        "totalTokenCount": 110,
                    },
                },
            )
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        assert any(
            "functionResponse" in part
            and part["functionResponse"]["name"] == "read_method"
            for turn in body["contents"]
            for part in turn["parts"]
        )
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-2.5-pro",
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "applicable": True,
                                            "interpretation": "Gemini works",
                                            "hypotheses": [],
                                        }
                                    )
                                }
                            ],
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 110,
                    "candidatesTokenCount": 25,
                    "totalTokenCount": 135,
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(endpoint)) as http:
        client = advisor.model_client(
            "gem-secret",
            "gemini-2.5-pro",
            provider="custom",
            protocol="google_gemini",
            base_url="https://generativelanguage.googleapis.com",
            http_client=http,
        )
        run = new_run(ResearchInput(question="PCA 压缩", mode="auto"), "gemini-2.5-pro")
        researcher = advisor.Advisor(None, "gemini-2.5-pro", KnowledgeBase(), client)
        answer = researcher.ask(run, "explore", "test", {}, advisor.Exploration, tools=True)
        assert answer is not None and answer.applicable
        assert answer.interpretation == "Gemini works"
        assert run["usage"] == {"requests": 2, "tokens": 245}


def test_check_model_anthropic_and_gemini_and_custom_404(monkeypatch):
    seen = []

    def fake_open(req, timeout):
        seen.append((req.full_url, dict(req.header_items())))
        if "/v1/models" in req.full_url:
            return io.BytesIO(b'{"data":[{"id":"claude-sonnet-4-5"}]}')
        if "/v1beta/models" in req.full_url:
            return io.BytesIO(b'{"models":[{"name":"models/gemini-2.5-pro"}]}')
        raise HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(advisor, "urlopen", fake_open)

    ant = advisor.check_model(
        "ant-key",
        "claude-sonnet-4-5",
        provider="custom",
        protocol="anthropic_messages",
        base_url="https://api.anthropic.com",
    )
    assert ant["ok"]
    assert seen[-1][0] == "https://api.anthropic.com/v1/models"
    assert seen[-1][1]["X-api-key"] == "ant-key"

    gem = advisor.check_model(
        "gem-key",
        "gemini-2.5-pro",
        provider="custom",
        protocol="google_gemini",
        base_url="https://generativelanguage.googleapis.com",
    )
    assert gem["ok"]
    assert seen[-1][0] == "https://generativelanguage.googleapis.com/v1beta/models"
    assert seen[-1][1]["X-goog-api-key"] == "gem-key"

    missing = advisor.check_model(
        "k",
        "custom-model",
        provider="custom",
        protocol="openai_chat",
        base_url="https://gateway.example/api",
    )
    assert not missing["ok"] and "HTTP 404" in missing["message"]


def test_settings_api_decoupled_provider_protocol_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    ws = Workspace(tmp_path)
    with TestClient(create_app(ws)) as c:
        initial = c.get("/api/settings").json()
        assert initial["provider"] == "deepseek"
        assert initial["protocol"] == "openai_chat"
        assert initial["base_url"] == llm.DEEPSEEK_BASE_URL

        # Invalid URL rejected
        assert (
            c.put(
                "/api/settings",
                json={"provider": "custom", "base_url": "ftp://bad.example"},
            ).status_code
            == 422
        )

        # Custom Anthropic endpoint with slash model ID
        res = c.put(
            "/api/settings",
            json={
                "provider": "custom",
                "protocol": "anthropic_messages",
                "base_url": "https://proxy.example/anthropic",
                "model": "anthropic/claude-sonnet-4:latest",
                "api_key": "secret-ant",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["provider"] == "custom"
        assert body["protocol"] == "anthropic_messages"
        assert body["base_url"] == "https://proxy.example/anthropic"
        assert body["model"] == "anthropic/claude-sonnet-4:latest"
        assert body["connected"]
        assert "secret-ant" not in res.text
        assert "secret-ant" not in (tmp_path / "settings.json").read_text()

        # Localhost custom endpoint is connected without API key
        local = c.put(
            "/api/settings",
            json={
                "provider": "custom",
                "protocol": "openai_chat",
                "base_url": "http://127.0.0.1:11434/v1",
                "model": "qwen3:32b",
                "saved_models": [
                    {
                        "provider": "deepseek",
                        "protocol": "openai_chat",
                        "base_url": llm.DEEPSEEK_BASE_URL,
                        "model": "deepseek-flash",
                    },
                    {
                        "provider": "custom",
                        "protocol": "anthropic_messages",
                        "base_url": "https://api.anthropic.com",
                        "model": "claude-sonnet-4-5",
                    },
                ],
            },
        )
        assert local.status_code == 200 and local.json()["connected"]
        assert len(local.json()["saved_models"]) == 2

        monkeypatch.setattr(
            advisor,
            "urlopen",
            lambda req, timeout: io.BytesIO(
                b'{"data":[{"id":"deepseek-flash"},{"id":"deepseek-v4-pro"}]}'
            ),
        )
        listed = c.post(
            "/api/settings/models",
            json={"provider": "deepseek", "api_key": "ds-test"},
        )
        assert listed.status_code == 200
        assert listed.json()["ok"]
        assert listed.json()["models"] == ["deepseek-flash", "deepseek-v4-pro"]
