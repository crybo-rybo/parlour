"""LLM client, prompt builder, and transactional NPC session manager."""

from parlour.llm.client import (
    LLMClient,
    LLMConfig,
    LLMError,
    LLMResponse,
    OpenAICompatClient,
    ScriptedLLMClient,
    ToolCall,
)
from parlour.llm.prompts import (
    build_system_prompt,
    build_turn_context,
    trim_history,
    without_turn_context,
)
from parlour.llm.session import SPEECH_ACK, NpcSessionManager

__all__ = [
    "LLMClient",
    "LLMConfig",
    "LLMError",
    "LLMResponse",
    "NpcSessionManager",
    "OpenAICompatClient",
    "SPEECH_ACK",
    "ScriptedLLMClient",
    "ToolCall",
    "build_system_prompt",
    "build_turn_context",
    "trim_history",
    "without_turn_context",
]
