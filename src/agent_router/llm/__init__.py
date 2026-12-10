"""LLM clients."""

from agent_router.config import Settings
from agent_router.llm.base import LLMClient, LLMError, Message
from agent_router.llm.fake import FakeLLM, ScriptedLLM


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("AGENT_ROUTER_LLM_PROVIDER=openai needs OPENAI_API_KEY to be set")
        from agent_router.llm.openai_client import OpenAIClient

        return OpenAIClient(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout_s=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
    return FakeLLM()


__all__ = ["FakeLLM", "LLMClient", "LLMError", "Message", "ScriptedLLM", "build_llm"]
