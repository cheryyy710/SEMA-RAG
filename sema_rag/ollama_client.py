"""Provider chat client wrapper compatible with LangChain's BaseChatModel.

Reads the following environment variables (can be overridden by constructor args):
- OLLAMA_HOST: e.g. https://ollama.com
- OLLAMA_API_KEY: Bearer token
- OLLAMA_MODEL: model name, e.g. deepseek-v3.1:671b-cloud
"""
import os
import re
import json
from datetime import datetime
from typing import Any, List, Optional, Union

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.callbacks.manager import CallbackManagerForLLMRun

try:
    from ollama import Client as OllamaClient
except Exception:  # pragma: no cover
    OllamaClient = None  # type: ignore

_TOKEN_COUNTER: dict[str, int] = {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "calls": 0,
    "failed_calls": 0,
}


def reset_token_counter() -> None:
    _TOKEN_COUNTER["prompt_tokens"] = 0
    _TOKEN_COUNTER["completion_tokens"] = 0
    _TOKEN_COUNTER["total_tokens"] = 0
    _TOKEN_COUNTER["calls"] = 0
    _TOKEN_COUNTER["failed_calls"] = 0


def get_token_counter() -> dict[str, int]:
    return dict(_TOKEN_COUNTER)


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_token_usage(response: Any) -> tuple[int, int]:
    """Best-effort token usage extraction.

    Ollama responses often include:
    - prompt_eval_count: prompt tokens
    - eval_count: completion tokens
    """
    try:
        usage = _get_attr_or_key(response, "usage", None)
        if usage is not None:
            prompt = _get_attr_or_key(usage, "prompt_tokens", 0) or 0
            completion = _get_attr_or_key(usage, "completion_tokens", 0) or 0
        else:
            prompt = _get_attr_or_key(response, "prompt_eval_count", 0) or 0
            completion = _get_attr_or_key(response, "eval_count", 0) or 0
        prompt_i = int(prompt) if str(prompt).strip() else 0
        completion_i = int(completion) if str(completion).strip() else 0
        if prompt_i < 0:
            prompt_i = 0
        if completion_i < 0:
            completion_i = 0
        return prompt_i, completion_i
    except Exception:
        return 0, 0


def _format_messages(messages: List[BaseMessage]) -> List[dict]:
    formatted: List[dict] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            formatted.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            formatted.append({"role": "assistant", "content": m.content})
        elif isinstance(m, SystemMessage):
            formatted.append({"role": "system", "content": m.content})
    return formatted


def _append_llm_log(entry: dict) -> None:
    log_path = os.getenv("OLLAMA_TRACE_LOG_PATH")
    if not log_path:
        return
    try:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        # Best-effort logging; do not break LLM calls on logging failures.
        return


class OllamaChatModel(BaseChatModel):
    """Chat model wrapper for the Ollama Cloud API."""

    model_name: str = os.getenv("OLLAMA_MODEL", "deepseek-v3.1:671b-cloud")
    temperature: float = 0.7
    max_retries: int = 2
    host: str = os.getenv("OLLAMA_HOST", "https://ollama.com")
    api_key: Optional[str] = os.getenv("OLLAMA_API_KEY")
    reasoning_effort: Optional[str] = None
    max_tokens: Optional[int] = None
    client: Optional[Any] = None
    provider: str = "ollama"
    base_url: Optional[str] = None

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_retries: int = 2,
        host: Optional[str] = None,
        api_key: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ):
        configured_model = model or os.getenv("OLLAMA_MODEL", "deepseek-v3.1:671b-cloud")
        super().__init__(
            model_name=configured_model or os.getenv("OLLAMA_MODEL", "deepseek-v3.1:671b-cloud"),
            temperature=temperature,
            max_retries=max_retries,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            **kwargs,
        )
        self.provider = "ollama"

        self.host = host or os.getenv("OLLAMA_HOST", "https://ollama.com")
        self.api_key = api_key or os.getenv("OLLAMA_API_KEY")
        self.api_key = (self.api_key or "").strip() or None

        if OllamaClient is None:
            raise RuntimeError(
                "The 'ollama' Python package is not installed. Run: pip install ollama"
            )
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        timeout = float(os.getenv("OLLAMA_REQUEST_TIMEOUT", "120"))
        self.client = OllamaClient(host=self.host, headers=headers, timeout=timeout)  # type: ignore

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        formatted_messages = _format_messages(messages)

        # Ollama Cloud treats a chat containing only system messages as a
        # model-load request (`done_reason=load`) and returns no content. Some
        # SystemMessage. Preserve that exact text while presenting it as a user
        # turn for the Ollama Cloud API.
        if (
            self.provider == "ollama"
            and formatted_messages
            and all(item.get("role") == "system" for item in formatted_messages)
        ):
            formatted_messages = [
                {
                    "role": "user",
                    "content": "\n\n".join(
                        str(item.get("content", "") or "")
                        for item in formatted_messages
                    ),
                }
            ]

        request_kwargs: dict = {
            "model": self.model_name,
            "messages": formatted_messages,
        }
        options: dict = {}
        temp_value = kwargs.pop("temperature", None)
        if temp_value is None and self.temperature is not None:
            temp_value = self.temperature
        if temp_value is not None:
            options["temperature"] = temp_value
        if self.max_tokens is not None and int(self.max_tokens) > 0:
            options["num_predict"] = int(self.max_tokens)
        if options:
            request_kwargs["options"] = options
        response_format = kwargs.pop("format", None)
        if response_format is not None:
            request_kwargs["format"] = response_format
        think = kwargs.pop("think", None)
        if think is None:
            effort = str(self.reasoning_effort or "").strip().lower()
            if effort in {"off", "none", "false", "disabled"}:
                think = False
        if think is not None:
            request_kwargs["think"] = think

        try:
            response = self.client.chat(**request_kwargs)  # type: ignore

            prompt_toks, completion_toks = _extract_token_usage(response)
            _TOKEN_COUNTER["prompt_tokens"] += int(prompt_toks)
            _TOKEN_COUNTER["completion_tokens"] += int(completion_toks)
            _TOKEN_COUNTER["total_tokens"] += int(prompt_toks) + int(completion_toks)
            _TOKEN_COUNTER["calls"] += 1

            content = ""
            if isinstance(response, dict):
                message = response.get("message") or {}
                content = message.get("content", "") or ""
            else:
                msg = getattr(response, "message", None)
                if msg is not None:
                    content = getattr(msg, "content", "") or ""
                else:
                    content = getattr(response, "content", "") or ""
            done_reason = str(_get_attr_or_key(response, "done_reason", "") or "")
            if not content and done_reason == "load":
                raise RuntimeError(
                    "Ollama returned done_reason=load with no generated content"
                )
            ai_message = AIMessage(content=str(content))
            _append_llm_log(
                {
                    "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                    "model": self.model_name,
                    "messages": formatted_messages,
                    "response": ai_message.content,
                    "prompt_tokens": int(prompt_toks),
                    "completion_tokens": int(completion_toks),
                }
            )
            chat_generation = ChatGeneration(message=ai_message)
            return ChatResult(generations=[chat_generation])
        except Exception as e:
            _TOKEN_COUNTER["failed_calls"] += 1
            raise RuntimeError(f"Ollama API call failed: {e}")

    def _llm_type(self) -> str:
        return self.provider

    def with_structured_output(self, schema: Any):
        return _OllamaStructuredOutputWrapper(self, schema)


class _OllamaStructuredOutputWrapper:
    """Wrapper that forces the model to produce JSON-structured outputs."""
    def __init__(self, llm: OllamaChatModel, schema: Any):
        self.llm = llm
        self.schema = schema

    def invoke(self, input_data: Union[str, List[BaseMessage]], **kwargs) -> Any:
        if isinstance(input_data, str):
            messages = [HumanMessage(content=input_data)]
        else:
            messages = input_data

        if messages and isinstance(messages[-1], HumanMessage):
            messages = messages.copy()
            messages[-1] = HumanMessage(
                content=(
                    f"{messages[-1].content}\n\n"
                    "You MUST respond with a single valid JSON object only, "
                    "with no extra commentary or formatting."
                )
            )

        # The prompts specify exact fields; JSON mode is validated locally.
        kwargs.setdefault("format", "json")
        result = self.llm._generate(messages, **kwargs)
        content = result.generations[0].message.content

        try:
            import json
            import re

            cleaned_content = (content or "").strip()

            json_str = None
            if "```json" in cleaned_content:
                json_start = cleaned_content.find("```json") + 7
                json_end = cleaned_content.find("```", json_start)
                json_str = cleaned_content[json_start:json_end].strip()
            elif "{" in cleaned_content and "}" in cleaned_content:
                json_match = re.search(r"\{[\s\S]*\}", cleaned_content)
                if json_match:
                    json_str = json_match.group(0)
            else:
                json_str = cleaned_content

            if json_str:
                parsed = json.loads(json_str)
                if hasattr(self.schema, "__fields__"):
                    return self.schema(**parsed)
                return parsed
            raise ValueError("No JSON found in response")
        except Exception as exc:
            schema_name = getattr(self.schema, "__name__", str(self.schema))
            raise RuntimeError(
                f"Structured output validation failed for {schema_name}: {exc}"
            ) from exc


