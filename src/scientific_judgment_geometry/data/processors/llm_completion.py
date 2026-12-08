from __future__ import annotations

import os
import time


def create_completion_fn(model: str | None = None, timeout: int = 30, max_retries: int = 3) -> "callable":
    """Create a completion function from environment-configured LLM.

    Env vars:
      LLM_MODEL         — model name (overrides code default and --model)
      OPENAI_API_KEY    — required for OpenAI-compatible
      OPENAI_BASE_URL   — optional custom endpoint
      ANTHROPIC_API_KEY — uses Claude via Anthropic SDK (fallback)

    Falls back to None (keyword extraction) if neither key is set.
    """

    model = os.getenv("LLM_MODEL") or model

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        base_url = os.getenv("OPENAI_BASE_URL") or None
        disable_thinking = os.getenv("LLM_DISABLE_THINKING", "1") not in ("0", "false", "no")
        return _OpenAICompletion(api_key=openai_key, base_url=base_url, model=model, timeout=timeout, max_retries=max_retries, disable_thinking=disable_thinking)

    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        return _AnthropicCompletion(api_key=anthropic_key, model=model, timeout=timeout, max_retries=max_retries)

    return None


class _AnthropicCompletion:
    def __init__(self, api_key: str, model: str | None, timeout: int, max_retries: int) -> None:
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model or "claude-sonnet-4-6"
        self._timeout = timeout
        self._max_retries = max_retries

    def __call__(self, prompt: str) -> str:
        last_error = None
        delays = [2, 4, 8]
        for attempt in range(self._max_retries):
            try:
                response = self._client.messages.create(
                    model=self._model,
                    max_tokens=4096,
                    system="You are a scientific peer review analyst. Respond in valid JSON only.",
                    messages=[{"role": "user", "content": prompt}],
                    timeout=self._timeout,
                )
                content = response.content[0].text
                return content
            except Exception as exc:
                last_error = exc
                if attempt < self._max_retries - 1:
                    time.sleep(delays[min(attempt, len(delays) - 1)])
        raise RuntimeError(f"Anthropic API failed after {self._max_retries} retries: {last_error}")


class _OpenAICompletion:
    def __init__(self, api_key: str, base_url: str | None, model: str | None, timeout: int, max_retries: int, disable_thinking: bool = True) -> None:
        try:
            import openai
        except ImportError:
            raise ImportError(
                "openai package is required for OpenAI-compatible APIs. "
                "Install it with: pip install openai"
            )

        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = openai.OpenAI(**kwargs)
        self._model = model or "gpt-4o"
        self._timeout = timeout
        self._max_retries = max_retries
        self._disable_thinking = disable_thinking

    def __call__(self, prompt: str) -> str:
        last_error = None
        delays = [2, 4, 8]
        for attempt in range(self._max_retries):
            try:
                kwargs = dict(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": "You are a scientific peer review analyst. Output valid JSON only, no thinking or explanation."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=4096,
                    timeout=self._timeout,
                )
                if self._disable_thinking:
                    kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                response = self._client.chat.completions.create(**kwargs)
                return response.choices[0].message.content or ""
            except Exception as exc:
                last_error = exc
                if attempt < self._max_retries - 1:
                    time.sleep(delays[min(attempt, len(delays) - 1)])
        raise RuntimeError(f"OpenAI API failed after {self._max_retries} retries: {last_error}")
