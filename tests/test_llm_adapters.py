import io
import json
from urllib.error import HTTPError

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from autorerep import advisor, llm
from autorerep.knowledge import KnowledgeBase
from autorerep.local import Workspace
from autorerep.planning import ResearchInput, new_run
from autorerep.server import create_app


def test_resolve_endpoint_presets_lock_and_unknown_falls_back_to_custom():
    ds = llm.resolve_endpoint("deepseek-flash")
    assert (ds.provider, ds.protocol, ds.base_url, ds.no_auth) == (
        "deepseek",
        "openai_chat",
        llm.DEEPSEEK_BASE_URL,
        False,
    )

    # Preset locks official protocol, base_url, and no_auth=False
    ds_override = llm.resolve_endpoint(
        "deepseek-flash",
        provider="deepseek",
        protocol="anthropic_messages",
        base_url="https://evil.example/v1",
        no_auth=True,
    )
    assert (ds_override.provider, ds_override.protocol, ds_override.base_url, ds_override.no_auth) == (
        "deepseek",
        "openai_chat",
        llm.DEEPSEEK_BASE_URL,
        False,
    )

    oa = llm.resolve_endpoint("gpt-6.3-astra")
    assert (oa.provider, oa.protocol, oa.base_url) == (
        "openai",
        "openai_responses",
        llm.OPENAI_BASE_URL,
    )

    # Unknown models always infer custom instead of silently routing to DeepSeek
    for unknown in ("qwen3-max", "llama3.1:8b", "claude-sonnet-4-5", "gemini-3.5-flash"):
        assert llm.resolve_endpoint(unknown).provider == "custom"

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


def test_custom_endpoints_never_leak_vendor_keys_and_isolate_by_host(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oa-official")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-official")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-official")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-official")
    monkeypatch.delenv("AUTOREREP_API_KEY", raising=False)
    monkeypatch.setenv("AUTOREREP_KB", "")

    ws = Workspace(tmp_path)
    # Custom OpenAI-compat relay must NOT pick up OPENAI_API_KEY
    ws.update(
        {
            "provider": "custom",
            "protocol": "openai_chat",
            "base_url": "https://relay-a.example/v1",
            "model": "qwen3-max",
        }
    )
    assert ws.key == ""

    # Custom Gemini relay must NOT pick up GEMINI_API_KEY
    ws.update(
        {
            "provider": "custom",
            "protocol": "google_gemini",
            "base_url": "https://gemini-relay.example",
            "model": "gemini-3.5-flash",
        }
    )
    assert ws.key == ""

    # Host-scoped key slots: key entered for relay A must NOT leak to relay B
    ws.update(
        {
            "provider": "custom",
            "protocol": "openai_chat",
            "base_url": "https://relay-a.example/v1",
            "model": "m1",
            "api_key": "KEY_FOR_A",
        }
    )
    assert ws.key == "KEY_FOR_A"

    ws.update(
        {
            "provider": "custom",
            "protocol": "openai_chat",
            "base_url": "https://relay-b.example/v1",
            "model": "m2",
        }
    )
    assert ws.key == ""

    # Switching back to relay A still remembers KEY_FOR_A
    ws.update(
        {
            "provider": "custom",
            "protocol": "openai_chat",
            "base_url": "https://relay-a.example/v1",
            "model": "m1",
        }
    )
    assert ws.key == "KEY_FOR_A"


def test_run_persists_model_endpoint_across_workspace_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.delenv("AUTOREREP_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oa")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds")

    ws = Workspace(tmp_path)
    ws.update(
        {
            "provider": "custom",
            "protocol": "openai_chat",
            "base_url": "https://relay.example/v1",
            "model": "qwen3-max",
            "api_key": "sk-relay",
        }
    )
    run = new_run(
        ResearchInput(question="PCA", mode="model"),
        ws.config["model"],
        endpoint=ws.endpoint(),
    )
    assert run["model_endpoint"] == {
        "provider": "custom",
        "protocol": "openai_chat",
        "base_url": "https://relay.example/v1",
        "no_auth": False,
    }
    assert "sk-relay" not in json.dumps(run)

    # Later switching settings to OpenAI must NOT re-route the older run
    ws.update({"provider": "openai", "model": "gpt-6.3-astra"})
    resolved = ws.endpoint_for_run(run)
    assert (resolved.provider, resolved.protocol, resolved.base_url, resolved.model) == (
        "custom",
        "openai_chat",
        "https://relay.example/v1",
        "qwen3-max",
    )
    assert ws.key_for_endpoint(resolved) == "sk-relay"


def test_open_model_client_supports_wrapped_factories_and_legacy_stubs():
    ep = llm.resolve_endpoint(
        "qwen3-max",
        provider="custom",
        protocol="openai_chat",
        base_url="https://lan.example/v1",
        no_auth=True,
    )
    seen = {}

    def wrapped(key, model, **kwargs):
        seen["args"] = (key, model, kwargs)
        return "wrapped-client"

    assert advisor.open_model_client(wrapped, "k", ep) == "wrapped-client"
    assert seen["args"] == (
        "k",
        "qwen3-max",
        {
            "provider": "custom",
            "protocol": "openai_chat",
            "base_url": "https://lan.example/v1",
            "no_auth": True,
        },
    )

    assert advisor.open_model_client(lambda k, m: (k, m), "k", ep) == ("k", "qwen3-max")


def test_custom_openai_chat_omits_deepseek_thinking_and_honors_no_auth():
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
            base_url="http://192.168.1.50:11434/v1",
            no_auth=True,
            http_client=http,
        )
        run = new_run(ResearchInput(question="PCA", mode="auto"), "qwen3:32b")
        researcher = advisor.Advisor(None, "qwen3:32b", KnowledgeBase(), client)
        answer = researcher.ask(run, "explore", "test", {}, advisor.Exploration)
        assert answer is not None and answer.applicable
        assert seen[0][0] == "http://192.168.1.50:11434/v1/chat/completions"
        assert "thinking" not in seen[0][1]


def test_anthropic_messages_wire_tool_json_retry_and_edge_cases():
    attempts = {"count": 0}

    def endpoint(req):
        body = json.loads(req.content)
        assert req.url.path == "/v1/messages"
        assert req.headers["x-api-key"] == "sk-ant-test"
        assert req.headers["anthropic-version"] == llm.ANTHROPIC_VERSION
        # Never send whitespace-only text blocks
        for m in body["messages"]:
            for block in m["content"]:
                if block.get("type") == "text":
                    assert block["text"].strip()
        if "tools" in body:
            attempts["count"] += 1
            if attempts["count"] == 1:
                return httpx.Response(529, json={"error": {"type": "overloaded_error"}})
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
        assert attempts["count"] == 2
        assert run["usage"] == {"requests": 2, "tokens": 275}

    # Verify empty HumanMessage and ToolMessage(status="error") formatting
    _, formatted = llm._format_anthropic_messages(
        [
            HumanMessage(content="   "),
            ToolMessage(content="boom", tool_call_id="toolu_1", status="error"),
        ]
    )
    assert formatted[0]["content"][0]["text"] == "(empty)"
    assert formatted[0]["content"][1]["is_error"] is True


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


def test_google_gemini_multiturn_thought_signature_and_schema():
    seen_requests = []

    def endpoint(req):
        body = json.loads(req.content)
        seen_requests.append(body)
        assert req.url.path == "/v1beta/models/gemini-3.5-flash:generateContent"
        assert req.headers["x-goog-api-key"] == "gem-secret"
        if len(seen_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "modelVersion": "gemini-3.5-flash",
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "id": "fc_1",
                                            "name": "read_method",
                                            "args": {"method_id": "M-F03-006"},
                                        },
                                        "thoughtSignature": "SIG_ROUND_1",
                                    }
                                ],
                            },
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 90,
                        "candidatesTokenCount": 20,
                        "thoughtsTokenCount": 15,
                        "totalTokenCount": 125,
                    },
                },
            )
        # Second turn MUST replay thoughtSignature verbatim on the functionCall part!
        model_turns = [t for t in body["contents"] if t["role"] == "model"]
        assert model_turns[0]["parts"][0]["thoughtSignature"] == "SIG_ROUND_1"
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-3.5-flash",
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
                                            "interpretation": "Gemini 3 multi-turn works",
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
            "gemini-3.5-flash",
            provider="custom",
            protocol="google_gemini",
            base_url="https://generativelanguage.googleapis.com",
            http_client=http,
        )
        run = new_run(ResearchInput(question="PCA 压缩", mode="auto"), "gemini-3.5-flash")
        researcher = advisor.Advisor(None, "gemini-3.5-flash", KnowledgeBase(), client)
        answer = researcher.ask(run, "explore", "test", {}, advisor.Exploration, tools=True)
        assert answer is not None and answer.applicable
        assert answer.interpretation == "Gemini 3 multi-turn works"
        assert run["usage"] == {"requests": 2, "tokens": 260}

    # Verify schema sanitizer: const -> enum, allOf merge, unsupported format dropped
    sanitized = llm._sanitize_gemini_schema(
        {
            "allOf": [
                {"properties": {"kind": {"const": "pca"}}, "required": ["kind"]},
                {"properties": {"url": {"type": "string", "format": "uri"}}},
            ]
        }
    )
    assert sanitized["properties"]["kind"] == {"enum": ["pca"], "type": "string"}
    assert "format" not in sanitized["properties"]["url"]
    assert sanitized["required"] == ["kind"]


def test_google_gemini_prompt_block_raises():
    def blocked(_req):
        return httpx.Response(
            200,
            json={"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}},
        )

    with httpx.Client(transport=httpx.MockTransport(blocked)) as http:
        client = advisor.model_client(
            "gem-secret",
            "gemini-3.5-flash",
            provider="custom",
            protocol="google_gemini",
            http_client=http,
        )
        with pytest.raises(ValueError, match="SAFETY"):
            client.invoke([HumanMessage(content="test")])


def test_check_model_anthropic_and_gemini_and_custom_404(monkeypatch):
    seen = []

    def fake_open(req, timeout):
        seen.append((req.full_url, dict(req.header_items())))
        if "/v1/models" in req.full_url:
            return io.BytesIO(b'{"data":[{"id":"claude-sonnet-4-5"}]}')
        if "/v1beta/models" in req.full_url:
            return io.BytesIO(b'{"models":[{"name":"models/gemini-3.5-flash"}]}')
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
        "gemini-3.5-flash",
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


def test_settings_api_decoupled_provider_protocol_no_auth_and_models(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("AUTOREREP_API_KEY", raising=False)
    ws = Workspace(tmp_path)
    with TestClient(create_app(ws)) as c:
        initial = c.get("/api/settings").json()
        assert initial["provider"] == "deepseek"
        assert initial["protocol"] == "openai_chat"
        assert initial["base_url"] == llm.DEEPSEEK_BASE_URL
        assert "deepseek" in initial["presets"] and "protocol_defaults" in initial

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

        # Localhost custom endpoint without no_auth is NOT falsely connected
        not_auth = c.put(
            "/api/settings",
            json={
                "provider": "custom",
                "protocol": "openai_chat",
                "base_url": "http://127.0.0.1:11434/v1",
                "model": "qwen3:32b",
                "no_auth": False,
            },
        )
        assert not_auth.status_code == 200 and not not_auth.json()["connected"]

        # Explicit no_auth works for LAN Ollama/vLLM too
        lan = c.put(
            "/api/settings",
            json={
                "provider": "custom",
                "protocol": "openai_chat",
                "base_url": "http://192.168.1.50:11434/v1",
                "no_auth": True,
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
                        "protocol": "openai_chat",
                        "base_url": "http://192.168.1.50:11434/v1",
                        "no_auth": True,
                        "model": "qwen3:32b",
                    },
                ],
            },
        )
        assert lan.status_code == 200 and lan.json()["connected"]
        assert len(lan.json()["saved_models"]) == 2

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


def test_dict_tool_choice_for_anthropic_and_gemini():
    @tool
    def ping(x: int) -> int:
        """Ping."""
        return x

    seen_ant = []

    def ant_endpoint(req):
        seen_ant.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "model": "claude-sonnet-4-5",
                "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "ping", "input": {"x": 2}}
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(ant_endpoint)) as http:
        client = advisor.model_client(
            "sk-ant-test",
            "claude-sonnet-4-5",
            provider="custom",
            protocol="anthropic_messages",
            http_client=http,
        )
        msg = client.bind_tools([ping], tool_choice={"type": "tool", "name": "ping"}).invoke(
            [HumanMessage(content="hi")]
        )
        assert seen_ant[0]["tool_choice"] == {"type": "tool", "name": "ping"}
        assert msg.tool_calls[0]["name"] == "ping"

    seen_gem = []

    def gem_endpoint(req):
        seen_gem.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-3.5-flash",
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [{"functionCall": {"name": "ping", "args": {"x": 3}}}],
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 15,
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(gem_endpoint)) as http:
        client = advisor.model_client(
            "gem-secret",
            "gemini-3.5-flash",
            provider="custom",
            protocol="google_gemini",
            http_client=http,
        )
        msg = client.bind_tools([ping], tool_choice={"type": "tool", "name": "ping"}).invoke(
            [HumanMessage(content="hi")]
        )
        assert seen_gem[0]["toolConfig"] == {
            "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["ping"]}
        }
        assert msg.tool_calls[0]["name"] == "ping"

        # String tool_choice continues to work
        client.bind_tools([ping], tool_choice="required").invoke([HumanMessage(content="hi")])
        assert seen_gem[1]["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}


def test_list_and_check_models_follow_pagination_for_anthropic_and_gemini(monkeypatch):
    seen_urls = []

    def fake_open(req, timeout):
        url = req.full_url
        seen_urls.append(url)
        if "/v1/models" in url:
            if "after_id=claude-p1-b" in url:
                return io.BytesIO(
                    json.dumps(
                        {
                            "data": [{"id": "claude-p1-b"}, {"id": "claude-page-2"}],
                            "has_more": False,
                            "last_id": "claude-page-2",
                        }
                    ).encode()
                )
            return io.BytesIO(
                json.dumps(
                    {
                        "data": [{"id": "claude-p1-a"}, {"id": "claude-p1-b"}],
                        "has_more": True,
                        "last_id": "claude-p1-b",
                    }
                ).encode()
            )
        if "/v1beta/models" in url:
            if "pageToken=tok-2" in url:
                return io.BytesIO(
                    json.dumps(
                        {
                            "models": [
                                {"name": "models/gemini-p1"},
                                {"name": "models/gemini-page-2"},
                            ]
                        }
                    ).encode()
                )
            return io.BytesIO(
                json.dumps(
                    {
                        "models": [{"name": "models/gemini-p1"}],
                        "nextPageToken": "tok-2",
                    }
                ).encode()
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(advisor, "urlopen", fake_open)

    ant_list = advisor.list_models(
        "ant-key",
        provider="custom",
        protocol="anthropic_messages",
        base_url="https://api.anthropic.com",
    )
    assert ant_list["ok"]
    assert ant_list["models"] == ["claude-p1-a", "claude-p1-b", "claude-page-2"]
    ant_check = advisor.check_model(
        "ant-key",
        "claude-page-2",
        provider="custom",
        protocol="anthropic_messages",
        base_url="https://api.anthropic.com",
    )
    assert ant_check["ok"]

    gem_list = advisor.list_models(
        "gem-key",
        provider="custom",
        protocol="google_gemini",
        base_url="https://generativelanguage.googleapis.com",
    )
    assert gem_list["ok"]
    assert gem_list["models"] == ["gemini-p1", "gemini-page-2"]
    gem_check = advisor.check_model(
        "gem-key",
        "gemini-page-2",
        provider="custom",
        protocol="google_gemini",
        base_url="https://generativelanguage.googleapis.com",
    )
    assert gem_check["ok"]


def test_taskbench_gallery_regeneration_uses_run_original_endpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from autorerep.openlab import gallery

    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.delenv("AUTOREREP_API_KEY", raising=False)
    ws = Workspace(tmp_path)

    # Endpoint A serves "shared-model"
    ws.update(
        {
            "provider": "custom",
            "protocol": "openai_chat",
            "base_url": "https://endpoint-a.example/v1",
            "model": "shared-model",
            "api_key": "KEY_A",
        }
    )
    run = new_run(
        ResearchInput(question="TaskBench gallery", mode="model"),
        "shared-model",
        endpoint=ws.endpoint(),
    )
    run["lab"] = {"kind": "taskbench"}

    # User later switches workspace to endpoint B with the SAME model ID
    ws.update(
        {
            "provider": "custom",
            "protocol": "openai_chat",
            "base_url": "https://endpoint-b.example/v1",
            "model": "shared-model",
            "api_key": "KEY_B",
        }
    )

    captured = {}

    class StubScientist:
        def __init__(self, key, model, kb, client=None, **kwargs):
            captured.update(key=key, model=model, **kwargs)

        def respond(self, record, messages, schema, validate):
            return SimpleNamespace(model_dump=lambda: {"interpretation": "ok", "order": [1], "focus": "none"})

    monkeypatch.setattr(gallery, "Scientist", StubScientist)
    context = {"panels": [{"id": 1}], "available_focus": ["none"]}
    gallery._curate(ws, context, run["model"], run=run)
    assert captured["base_url"] == "https://endpoint-a.example/v1"
    assert captured["key"] == "KEY_A"
    assert captured["model"] == "shared-model"
