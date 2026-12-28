"""Decoupled protocol, endpoint, provider and model adapters with minimal dependencies."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from pydantic import ConfigDict, Field

ProviderName = Literal["deepseek", "openai", "custom"]
ProtocolName = Literal[
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
    "google_gemini",
]

PROVIDERS: tuple[ProviderName, ...] = ("deepseek", "openai", "custom")
PROTOCOLS: tuple[ProtocolName, ...] = (
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
    "google_gemini",
)

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
OPENAI_BASE_URL = "https://api.openai.com/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
ANTHROPIC_VERSION = "2023-06-01"

PROTOCOL_DEFAULTS: dict[ProtocolName, str] = {
    "openai_chat": OPENAI_BASE_URL,
    "openai_responses": OPENAI_BASE_URL,
    "anthropic_messages": ANTHROPIC_BASE_URL,
    "google_gemini": GEMINI_BASE_URL,
}

PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {
        "provider": "deepseek",
        "protocol": "openai_chat",
        "base_url": DEEPSEEK_BASE_URL,
        "default_model": "deepseek-flash",
    },
    "openai": {
        "provider": "openai",
        "protocol": "openai_responses",
        "base_url": OPENAI_BASE_URL,
        "default_model": "gpt-6.3-astra",
    },
}

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.S | re.I)


@dataclass(frozen=True)
class ModelEndpoint:
    provider: ProviderName
    protocol: ProtocolName
    base_url: str
    model: str


def is_openai_model(model: str) -> bool:
    return model.strip().startswith(("gpt-", "o1", "o3", "o4"))


def is_anthropic_model(model: str) -> bool:
    return model.strip().lower().startswith("claude-")


def is_gemini_model(model: str) -> bool:
    lower = model.strip().lower()
    return lower.startswith(("gemini-", "models/gemini-"))


def infer_provider(model: str) -> ProviderName:
    if is_openai_model(model):
        return "openai"
    if is_anthropic_model(model) or is_gemini_model(model):
        return "custom"
    return "deepseek"


def infer_protocol(model: str, provider: str | None = None) -> ProtocolName:
    if provider == "openai":
        return "openai_responses"
    if provider == "deepseek":
        return "openai_chat"
    if is_anthropic_model(model):
        return "anthropic_messages"
    if is_gemini_model(model):
        return "google_gemini"
    if is_openai_model(model):
        return "openai_responses"
    return "openai_chat"


def default_base_url(provider: ProviderName, protocol: ProtocolName) -> str:
    if provider in PRESETS:
        return PRESETS[provider]["base_url"]
    return PROTOCOL_DEFAULTS[protocol]


def resolve_endpoint(
    model: str,
    *,
    provider: str | None = None,
    protocol: str | None = None,
    base_url: str | None = None,
) -> ModelEndpoint:
    clean_model = (model or "").strip()
    resolved_provider: ProviderName = (
        provider if provider in PROVIDERS else infer_provider(clean_model)
    )
    if resolved_provider in PRESETS:
        preset = PRESETS[resolved_provider]
        resolved_protocol: ProtocolName = (
            protocol if protocol in PROTOCOLS else preset["protocol"]  # type: ignore[assignment]
        )
        resolved_url = (base_url or "").strip() or preset["base_url"]
    else:
        resolved_protocol = (
            protocol if protocol in PROTOCOLS else infer_protocol(clean_model, "custom")
        )
        resolved_url = (base_url or "").strip() or PROTOCOL_DEFAULTS[resolved_protocol]
    return ModelEndpoint(
        provider=resolved_provider,
        protocol=resolved_protocol,
        base_url=resolved_url.rstrip("/"),
        model=clean_model,
    )


def is_deepseek_endpoint(endpoint: ModelEndpoint) -> bool:
    if endpoint.protocol != "openai_chat":
        return False
    if endpoint.provider == "deepseek":
        return True
    host = (urlsplit(endpoint.base_url).hostname or "").lower()
    return host.endswith("deepseek.com")


def is_local_endpoint(base_url: str) -> bool:
    host = (urlsplit(base_url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def env_key_names(provider: ProviderName, protocol: ProtocolName) -> tuple[str, ...]:
    if provider == "deepseek":
        return ("DEEPSEEK_API_KEY", "DS_APIKEY")
    if provider == "openai":
        return ("OPENAI_API_KEY",)
    if protocol == "anthropic_messages":
        return ("AUTOREREP_API_KEY", "ANTHROPIC_API_KEY")
    if protocol == "google_gemini":
        return ("AUTOREREP_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
    return ("AUTOREREP_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")


def key_slot(provider: ProviderName, protocol: ProtocolName) -> str:
    if provider in PRESETS:
        return provider
    return f"custom:{protocol}"


def _strip_json_fence(text: str) -> str:
    match = _FENCE_RE.match(text or "")
    return match.group(1).strip() if match else text


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content) if content is not None else ""


def _openai_tool_spec(tool_obj: Any) -> dict[str, Any]:
    spec = convert_to_openai_tool(tool_obj)
    return spec["function"] if "function" in spec else spec


def _anthropic_url(base_url: str, path: str) -> str:
    root = base_url.rstrip("/")
    suffix = path.lstrip("/")
    if root.endswith("/v1"):
        return f"{root}/{suffix}"
    return f"{root}/v1/{suffix}"


def _gemini_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith(("/v1beta", "/v1")):
        return root
    return f"{root}/v1beta"


def _gemini_model_path(model: str) -> str:
    clean = model.strip()
    return clean if clean.startswith("models/") else f"models/{clean}"


def _sanitize_gemini_schema(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema
    cleaned: dict[str, Any] = {}
    nullable = False
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        non_null = []
        for branch in schema["anyOf"]:
            if isinstance(branch, dict) and branch.get("type") == "null":
                nullable = True
            else:
                non_null.append(branch)
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            merged = {
                k: v for k, v in schema.items() if k not in {"anyOf", "default", "title", "$schema"}
            }
            merged.update(non_null[0])
            result = _sanitize_gemini_schema(merged)
            if nullable and isinstance(result, dict):
                result["nullable"] = True
            return result
    skip = {"additionalProperties", "$schema", "title", "default", "examples", "const"}
    for key, value in schema.items():
        if key in skip:
            continue
        if key == "type" and isinstance(value, list):
            non_null = [t for t in value if t != "null"]
            if "null" in value:
                nullable = True
            if non_null:
                cleaned["type"] = non_null[0]
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned["properties"] = {
                prop: _sanitize_gemini_schema(sub) for prop, sub in value.items()
            }
        elif key == "items":
            cleaned["items"] = _sanitize_gemini_schema(value)
        elif key in {"anyOf", "oneOf"} and isinstance(value, list):
            cleaned[key] = [_sanitize_gemini_schema(sub) for sub in value]
        else:
            cleaned[key] = value
    if nullable:
        cleaned["nullable"] = True
    return cleaned


def _format_anthropic_messages(
    messages: list[BaseMessage],
    *,
    json_mode: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    formatted: list[dict[str, Any]] = []

    def append_turn(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if formatted and formatted[-1]["role"] == role:
            formatted[-1]["content"].extend(blocks)
        else:
            formatted.append({"role": role, "content": list(blocks)})

    for msg in messages:
        if isinstance(msg, SystemMessage):
            text = _message_text(msg.content).strip()
            if text:
                system_parts.append(text)
        elif isinstance(msg, HumanMessage):
            text = _message_text(msg.content)
            append_turn("user", [{"type": "text", "text": text or " "}])
        elif isinstance(msg, AIMessage):
            blocks: list[dict[str, Any]] = []
            text = _message_text(msg.content)
            if text:
                blocks.append({"type": "text", "text": text})
            for call in msg.tool_calls or []:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id") or f"toolu_{uuid4().hex[:20]}",
                        "name": call["name"],
                        "input": call.get("args") if isinstance(call.get("args"), dict) else {},
                    }
                )
            append_turn("assistant", blocks)
        elif isinstance(msg, ToolMessage):
            append_turn(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": _message_text(msg.content),
                    }
                ],
            )
        else:
            text = _message_text(msg.content)
            if text:
                append_turn("user", [{"type": "text", "text": text}])

    if json_mode:
        system_parts.append(
            "Respond with a single valid JSON object only. Do not wrap it in markdown code fences."
        )
    return "\n\n".join(system_parts), formatted


def _format_gemini_messages(
    messages: list[BaseMessage],
) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}

    def append_turn(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": list(parts)})

    for msg in messages:
        if isinstance(msg, SystemMessage):
            text = _message_text(msg.content).strip()
            if text:
                system_parts.append(text)
        elif isinstance(msg, HumanMessage):
            text = _message_text(msg.content)
            append_turn("user", [{"text": text or " "}])
        elif isinstance(msg, AIMessage):
            parts: list[dict[str, Any]] = []
            text = _message_text(msg.content)
            if text:
                parts.append({"text": text})
            for call in msg.tool_calls or []:
                cid = call.get("id") or ""
                if cid:
                    tool_names[cid] = call["name"]
                parts.append(
                    {
                        "functionCall": {
                            "name": call["name"],
                            "args": call.get("args") if isinstance(call.get("args"), dict) else {},
                        }
                    }
                )
            append_turn("model", parts)
        elif isinstance(msg, ToolMessage):
            name = msg.name or tool_names.get(msg.tool_call_id) or "tool"
            raw = _message_text(msg.content)
            try:
                parsed = json.loads(raw)
                response_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
            except (ValueError, TypeError):
                response_obj = {"result": raw}
            append_turn(
                "user",
                [
                    {
                        "functionResponse": {
                            "name": name,
                            "response": response_obj,
                        }
                    }
                ],
            )
        else:
            text = _message_text(msg.content)
            if text:
                append_turn("user", [{"text": text}])

    return "\n\n".join(system_parts), contents


class AnthropicMessagesChatModel(BaseChatModel):
    """Minimal LangChain ChatModel over Anthropic Messages API (/v1/messages)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    api_key: str
    base_url: str = ANTHROPIC_BASE_URL
    timeout: float = 180.0
    max_tokens: int = 8192
    anthropic_version: str = ANTHROPIC_VERSION
    http_client: httpx.Client | None = Field(default=None, exclude=True)

    @property
    def _llm_type(self) -> str:
        return "anthropic_messages"

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Any:
        formatted = []
        for item in tools:
            fn = _openai_tool_spec(item)
            formatted.append(
                {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters")
                    or {"type": "object", "properties": {}},
                }
            )
        bound: dict[str, Any] = {"tools": formatted, **kwargs}
        if tool_choice is not None:
            bound["tool_choice"] = tool_choice
        return self.bind(**bound)

    def _post(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        url = _anthropic_url(self.base_url, "messages")
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
        }
        if self.http_client is not None:
            res = self.http_client.post(url, json=payload, headers=headers, timeout=timeout)
            res.raise_for_status()
            return res.json()
        with httpx.Client(timeout=timeout) as client:
            res = client.post(url, json=payload, headers=headers)
            res.raise_for_status()
            return res.json()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        tool_choice = kwargs.get("tool_choice")
        response_format = kwargs.get("response_format")
        json_mode = isinstance(response_format, dict) and response_format.get("type") in {
            "json_object",
            "json_schema",
        } and not tools
        system_text, formatted_messages = _format_anthropic_messages(
            messages, json_mode=json_mode
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(kwargs.get("max_tokens") or self.max_tokens),
            "messages": formatted_messages,
        }
        if system_text:
            payload["system"] = system_text
        if stop:
            payload["stop_sequences"] = stop
        if tools:
            payload["tools"] = tools
            if tool_choice in {"required", "any"}:
                payload["tool_choice"] = {"type": "any"}
            elif tool_choice == "auto":
                payload["tool_choice"] = {"type": "auto"}
            elif tool_choice == "none":
                payload["tool_choice"] = {"type": "none"}
            elif isinstance(tool_choice, str):
                payload["tool_choice"] = {"type": "tool", "name": tool_choice}
            elif isinstance(tool_choice, dict):
                payload["tool_choice"] = tool_choice

        timeout = float(kwargs.get("timeout") or self.timeout)
        body = self._post(payload, timeout)
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in body.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "name": block["name"],
                        "args": block.get("input") if isinstance(block.get("input"), dict) else {},
                        "id": block.get("id") or f"toolu_{uuid4().hex[:20]}",
                        "type": "tool_call",
                    }
                )
        content = "\n".join(p for p in text_parts if p)
        if json_mode and content:
            content = _strip_json_fence(content)
        usage_raw = body.get("usage") or {}
        in_tok = int(usage_raw.get("input_tokens") or 0)
        out_tok = int(usage_raw.get("output_tokens") or 0)
        ai_msg = AIMessage(
            content=content,
            tool_calls=tool_calls,
            usage_metadata={
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            },
            response_metadata={
                "model_name": body.get("model", self.model),
                "stop_reason": body.get("stop_reason"),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


class GoogleGeminiChatModel(BaseChatModel):
    """Minimal LangChain ChatModel over Google Gemini generateContent API."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    api_key: str
    base_url: str = GEMINI_BASE_URL
    timeout: float = 180.0
    http_client: httpx.Client | None = Field(default=None, exclude=True)

    @property
    def _llm_type(self) -> str:
        return "google_gemini"

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Any:
        declarations = []
        for item in tools:
            fn = _openai_tool_spec(item)
            decl: dict[str, Any] = {
                "name": fn["name"],
                "description": fn.get("description", ""),
            }
            params = fn.get("parameters")
            if isinstance(params, dict) and params.get("properties"):
                decl["parameters"] = _sanitize_gemini_schema(params)
            declarations.append(decl)
        bound: dict[str, Any] = {"tools": declarations, **kwargs}
        if tool_choice is not None:
            bound["tool_choice"] = tool_choice
        return self.bind(**bound)

    def _post(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        root = _gemini_root(self.base_url)
        url = f"{root}/{_gemini_model_path(self.model)}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "content-type": "application/json",
        }
        if self.http_client is not None:
            res = self.http_client.post(url, json=payload, headers=headers, timeout=timeout)
            res.raise_for_status()
            return res.json()
        with httpx.Client(timeout=timeout) as client:
            res = client.post(url, json=payload, headers=headers)
            res.raise_for_status()
            return res.json()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        tool_choice = kwargs.get("tool_choice")
        response_format = kwargs.get("response_format")
        json_mode = isinstance(response_format, dict) and response_format.get("type") in {
            "json_object",
            "json_schema",
        } and not tools

        system_text, contents = _format_gemini_messages(messages)
        payload: dict[str, Any] = {"contents": contents}
        if system_text:
            payload["systemInstruction"] = {"parts": [{"text": system_text}]}

        gen_cfg: dict[str, Any] = {}
        if stop:
            gen_cfg["stopSequences"] = stop
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        if gen_cfg:
            payload["generationConfig"] = gen_cfg

        if tools:
            payload["tools"] = [{"functionDeclarations": tools}]
            if tool_choice in {"required", "any"}:
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
            elif tool_choice == "auto":
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
            elif tool_choice == "none":
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
            elif isinstance(tool_choice, str):
                payload["toolConfig"] = {
                    "functionCallingConfig": {
                        "mode": "ANY",
                        "allowedFunctionNames": [tool_choice],
                    }
                }

        timeout = float(kwargs.get("timeout") or self.timeout)
        body = self._post(payload, timeout)
        candidates = body.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if "text" in part and not part.get("thought"):
                text_parts.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    {
                        "name": fc["name"],
                        "args": fc.get("args") if isinstance(fc.get("args"), dict) else {},
                        "id": fc.get("id") or f"call_{uuid4().hex[:20]}",
                        "type": "tool_call",
                    }
                )
        content = "\n".join(p for p in text_parts if p)
        if json_mode and content:
            content = _strip_json_fence(content)
        usage_raw = body.get("usageMetadata") or {}
        in_tok = int(usage_raw.get("promptTokenCount") or 0)
        out_tok = int(usage_raw.get("candidatesTokenCount") or 0)
        total_tok = int(usage_raw.get("totalTokenCount") or (in_tok + out_tok))
        ai_msg = AIMessage(
            content=content,
            tool_calls=tool_calls,
            usage_metadata={
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": total_tok,
            },
            response_metadata={
                "model_name": body.get("modelVersion", self.model),
                "finish_reason": candidates[0].get("finishReason") if candidates else None,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


def build_chat_model(
    key: str,
    model: str,
    *,
    provider: str | None = None,
    protocol: str | None = None,
    base_url: str | None = None,
    http_client: httpx.Client | None = None,
) -> BaseChatModel:
    endpoint = resolve_endpoint(
        model,
        provider=provider,
        protocol=protocol,
        base_url=base_url,
    )
    effective_key = key or ("local-no-key" if is_local_endpoint(endpoint.base_url) else "")
    if endpoint.protocol == "anthropic_messages":
        return AnthropicMessagesChatModel(
            model=endpoint.model,
            api_key=effective_key,
            base_url=endpoint.base_url,
            http_client=http_client,
        )
    if endpoint.protocol == "google_gemini":
        return GoogleGeminiChatModel(
            model=endpoint.model,
            api_key=effective_key,
            base_url=endpoint.base_url,
            http_client=http_client,
        )
    if endpoint.protocol == "openai_responses":
        kwargs: dict[str, Any] = {
            "model": endpoint.model,
            "api_key": effective_key,
            "base_url": endpoint.base_url,
            "timeout": 240,
            "max_retries": 1,
            "use_responses_api": True,
            "output_version": "v0",
            "store": False,
        }
        if http_client is not None:
            kwargs["http_client"] = http_client
        return ChatOpenAI(**kwargs)
    kwargs = {
        "model": endpoint.model,
        "api_key": effective_key,
        "base_url": endpoint.base_url,
        "timeout": 85 if is_deepseek_endpoint(endpoint) else 180,
        "max_retries": 1,
    }
    if is_deepseek_endpoint(endpoint):
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    if http_client is not None:
        kwargs["http_client"] = http_client
    return ChatOpenAI(**kwargs)
