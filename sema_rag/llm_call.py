"""Small shared invocation helper for the faithful SEMA-RAG runner."""

from langchain_core.messages import HumanMessage

from .ollama_client import OllamaChatModel


def call(llm: OllamaChatModel, prompt: str, stop: list[str] | None = None) -> str:
    """Invoke Ollama Cloud and normalize the response to plain text."""
    result = llm.invoke([HumanMessage(content=prompt)], stop=[s for s in (stop or []) if s])
    content = str(getattr(result, "content", result))
    for marker in stop or []:
        if marker and marker in content:
            content = content.split(marker, 1)[0]
    return content
