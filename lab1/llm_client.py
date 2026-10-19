import os
import time
from dataclasses import dataclass
from typing import Any, Optional
from dotenv import load_dotenv

load_dotenv()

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
    def __init__(self, model: Optional[str] = None):
        from google import genai

        self.model = model or "gemini-3.5-flash"
        self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.calls = 0

    def chat(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        schema=None,
        max_tokens: Optional[int] = None,
        thinking: Optional[str] = None,
    ) -> ChatResult:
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
                    model=self.model, contents=prompt, config=config
                )
                self.calls += 1
                break
            except errors.ClientError as exc:
                if exc.code != 429:
                    raise
                time.sleep(25)
            except errors.ServerError:
                wait = min(4 * 2 ** (attempt - 1), 60)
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

    def count_tokens(self, text: str) -> int:
        return self._client.models.count_tokens(model=self.model, contents=text).total_tokens