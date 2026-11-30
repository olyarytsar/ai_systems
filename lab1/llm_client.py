import os
import time
import typing
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

TIMEOUT_S = 120


@dataclass
class Usage:
    prompt_tokens: int
    thinking_tokens: int
    answer_tokens: int


@dataclass
class ChatResult:
    text: str
    usage: Usage
    parsed: Any = None
    raw: Any = None


class LLMClient:
    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        self.provider = (provider or os.environ.get("LLM_PROVIDER", "gemini")).lower()
        self.calls = 0

        if self.provider == "gemini":
            self._init_gemini()
        elif self.provider == "openrouter":
            self._init_openrouter()
        else:
            raise ValueError(f"Unknown LLM_PROVIDER {self.provider!r}. "
                             "Use 'gemini' or 'openrouter'.")
        if model:
            self.model = model
        elif self.provider == "openrouter" and os.environ.get("OPENROUTER_MODEL"):
            self.model = os.environ["OPENROUTER_MODEL"]

    def _init_gemini(self) -> None:
        from google import genai

        self.model = "gemini-3.5-flash"
        self._client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=genai.types.HttpOptions(timeout=TIMEOUT_S * 1000),
        )

    def _chat_gemini(self, prompt, *, system, temperature, schema, max_tokens, thinking, history):
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json" if schema else None,
            response_schema=schema,
            thinking_config=types.ThinkingConfig(thinking_level=thinking.upper()) if thinking else None,
        )

        for attempt in range(1, 7):
            try:
                response = self._client.models.generate_content(
                    model=self.model, contents=_gemini_contents(history, prompt), config=config
                )
                self.calls += 1
                break
            except errors.ClientError as exc:
                if exc.code != 429:
                    raise
                if "PerDay" in str(exc):
                    raise RuntimeError(
                        f"{self.model}: daily limit reached (free tier). "
                        "Switch LLM_PROVIDER in .env (openrouter)."
                    ) from exc
                print(f"  [rate limited. waiting 25s, attempt {attempt}]")
                time.sleep(25)
            except errors.ServerError:
                wait = min(4 * 2 ** (attempt - 1), 60)
                print(f"  [503, model busy. waiting {wait}s, attempt {attempt}/6]")
                time.sleep(wait)
        else:
            raise RuntimeError(f"{self.model} stayed unavailable across 6 attempts.")

        usage = response.usage_metadata
        return ChatResult(
            text=(response.text or "").strip(),
            usage=Usage(
                prompt_tokens=usage.prompt_token_count or 0,
                thinking_tokens=usage.thoughts_token_count or 0,
                answer_tokens=usage.candidates_token_count or 0,
            ),
            parsed=getattr(response, "parsed", None),
            raw=response,
        )

    def _count_tokens_gemini(self, text: str, history) -> int:
        return self._client.models.count_tokens(
            model=self.model, contents=_gemini_contents(history, text)
        ).total_tokens

    def _init_openrouter(self) -> None:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("No OPENROUTER_API_KEY in .env  (openrouter.ai -> Settings -> API Keys)")
        self.model = "nvidia/nemotron-3-ultra-550b-a55b:free"
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self._url = "https://openrouter.ai/api/v1/chat/completions"

    def _chat_openrouter(self, prompt, *, system, temperature, schema, max_tokens, thinking, history):
        import requests

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        for role, text in history or ():
            messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": prompt})

        body: dict = {"model": self.model, "messages": messages}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_completion_tokens"] = max_tokens
        if thinking is not None:
            body["reasoning_effort"] = {"minimal": "none"}.get(thinking.lower(), thinking.lower())

        wrapped_list = False
        if schema is not None:
            json_schema, wrapped_list = _to_json_schema(schema)
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True,
                                "schema": _strict(json_schema)},
            }

        response = requests.post(self._url, headers=self._headers, json=body, timeout=TIMEOUT_S)
        response.raise_for_status()
        self.calls += 1
        result = response.json()

        content = result["choices"][0]["message"].get("content") or ""
        usage = result.get("usage") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        completion = usage.get("completion_tokens") or 0

        parsed = None
        if schema is not None and content:
            parsed = _parse_schema(schema, content, wrapped_list)

        return ChatResult(
            text=content.strip(),
            usage=Usage(
                prompt_tokens=usage.get("prompt_tokens") or 0,
                thinking_tokens=reasoning,
                answer_tokens=completion - reasoning,
            ),
            parsed=parsed,
            raw=result,
        )
    
    def chat(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        schema=None,
        max_tokens: Optional[int] = None,
        thinking: Optional[str] = None,
        history: Optional[list[tuple[str, str]]] = None,
    ) -> ChatResult:
        _check_roles(history)
        if self.provider == "gemini":
            return self._chat_gemini(
                prompt, system=system, temperature=temperature, schema=schema,
                max_tokens=max_tokens, thinking=thinking, history=history,
            )
        return self._chat_openrouter(
            prompt, system=system, temperature=temperature, schema=schema,
            max_tokens=max_tokens, thinking=thinking, history=history,
        )

    def count_tokens(self, text: str, *, history: Optional[list[tuple[str, str]]] = None) -> int:
        if self.provider != "gemini":
            raise NotImplementedError("count_tokens() is only available on the gemini backend.")
        _check_roles(history)
        return self._count_tokens_gemini(text, history)


_GEMINI_ROLES = {"user": "user", "assistant": "model"}


def _check_roles(history) -> None:
    for role, _text in history or ():
        if role not in _GEMINI_ROLES:
            raise ValueError(f"history role {role!r}: use 'user' or 'assistant'")


def _gemini_contents(history, prompt: str):
    if not history:
        return prompt
    from google.genai import types

    turns = [(_GEMINI_ROLES[role], text) for role, text in history] + [("user", prompt)]
    return [types.Content(role=role, parts=[types.Part(text=text)]) for role, text in turns]


def _to_json_schema(schema):
    from pydantic import TypeAdapter

    origin = typing.get_origin(schema)
    is_list = origin in (list, typing.List)
    json_schema = TypeAdapter(schema).json_schema()

    if is_list:
        defs = json_schema.pop("$defs", None)
        wrapper = {"type": "object", "properties": {"items": json_schema}, "required": ["items"]}
        if defs:
            wrapper["$defs"] = defs
        return wrapper, True
    return json_schema, False


def _strict(node):
    if isinstance(node, dict):
        node.pop("default", None)
        if "const" in node:
            node["enum"] = [node.pop("const")]
        if node.get("type") == "object":
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}))
        for value in node.values():
            _strict(value)
    elif isinstance(node, list):
        for value in node:
            _strict(value)
    return node


def _parse_schema(schema, content: str, wrapped_list: bool):
    import json

    from pydantic import TypeAdapter

    data = json.loads(content)
    if wrapped_list:
        data = data["items"]
    return TypeAdapter(schema).validate_python(data)