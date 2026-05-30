"""Conversation support for Local OpenAI LLM."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

from homeassistant.components import conversation
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT, MATCH_ALL
from homeassistant.helpers import llm

from .const import (
    CONF_PARALLEL_TOOL_CALLS,
    CONF_SERVER_TYPE,
    DOMAIN,
    SERVER_TYPE_DEEPSEEK,
    SERVER_TYPE_GENERIC,
    SERVER_TYPE_LLAMACPP,
    CONF_HINDSIGHT_DEFAULT_RETAIN_ON_TURN,
    CONF_HINDSIGHT_ENABLED,
    CONF_HINDSIGHT_OPTIONS,
    CONF_HINDSIGHT_RETAIN_ON_TURN,
)
from .entity import LocalAiEntity
from .hindsight import HindsightError

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

    from . import LocalAiConfigEntry


def _get_conversation_entity(
    server_type: str,
) -> type[LocalAiConversationEntity]:
    if getattr(_get_conversation_entity, "entity_map", None) is None:
        from .entities.deepseek import DeepSeekConversationEntity  # noqa: PLC0415
        from .entities.llama_cpp import LlamaCppConversationEntity  # noqa: PLC0415

        _get_conversation_entity.entity_map = {
            SERVER_TYPE_DEEPSEEK: DeepSeekConversationEntity,
            SERVER_TYPE_LLAMACPP: LlamaCppConversationEntity,
        }
    return _get_conversation_entity.entity_map.get(
        server_type, LocalAiConversationEntity
    )


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: LocalAiConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up conversation entities."""
    entity_cls = _get_conversation_entity(
        config_entry.data.get(CONF_SERVER_TYPE, SERVER_TYPE_GENERIC),
    )
    for subentry_id, subentry in config_entry.subentries.items():
        if subentry.subentry_type != "conversation":
            continue
        async_add_entities(
            [entity_cls(config_entry, subentry)],
            config_subentry_id=subentry_id,
        )


class LocalAiConversationEntity(LocalAiEntity, conversation.ConversationEntity):
    """Local OpenAI LLM conversation agent."""

    _attr_name = None
    _attr_supports_streaming = True

    def __init__(self, entry: LocalAiConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the agent."""
        super().__init__(entry, subentry)
        if self.subentry.data.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return MATCH_ALL

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process the user input and call the API."""
        options = self.subentry.data
        system_prompt = options.get(CONF_PROMPT)
        parallel_tool_calls = options.get(CONF_PARALLEL_TOOL_CALLS, True)

        hass_apis = [api.id for api in llm.async_get_apis(self.hass)]

        # Filter out any tool providers that no longer exist
        llm_apis = options.get(CONF_LLM_HASS_API, [])
        llm_apis = [api for api in llm_apis if api in hass_apis]

        try:
            await chat_log.async_provide_llm_data(
                user_input.as_llm_context(DOMAIN),
                llm_apis,
                system_prompt,
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        await self._async_handle_chat_log(
            chat_log, user_input=user_input, parallel_tool_calls=parallel_tool_calls
        )
        # Retain the conversation to Hindsight memory after the turn completes
        if self.hindsight:
            await self._async_retain_to_hindsight(user_input, chat_log)

        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    async def _async_retain_to_hindsight(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> None:
        """Retain the conversation exchange to Hindsight memory."""
        hindsight_opts = self.subentry.data.get(CONF_HINDSIGHT_OPTIONS, {})
        retain_on_turn = hindsight_opts.get(
            CONF_HINDSIGHT_RETAIN_ON_TURN, CONF_HINDSIGHT_DEFAULT_RETAIN_ON_TURN
        )
        if not retain_on_turn:
            return

        bank_id = self._get_hindsight_bank_id()

        # Build conversation content from chat_log
        parts = []
        for content in chat_log.content:
            if content.role in ("user", "assistant") and content.content:
                role_label = content.role.capitalize()
                parts.append(f"{role_label}: {content.content}")

        if not parts:
            return

        conversation_text = "\n".join(parts)

        try:
            await self.hindsight.retain(
                bank_id=bank_id,
                content=conversation_text,
                context=f"Home Assistant conversation with {self.subentry.title}",
                document_id=user_input.conversation_id,
                update_mode="append",
            )
        except HindsightError:
            raise
        except Exception as err:
            _LOGGER.debug("Hindsight retain failed: %s", err)
