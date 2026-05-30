"""Hindsight memory client for Local OpenAI LLM."""

from __future__ import annotations

import logging
import sys
from typing import Any
import asyncio

import aiohttp
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from custom_components.local_openai import LOGGER

try:
    from hindsight_client import Hindsight

    _HINDSIGHT_AVAILABLE = True
except ImportError:
    Hindsight = None  # type: ignore[assignment,misc]
    _HINDSIGHT_AVAILABLE = False

class HindsightError(Exception):
    pass


class HindsightClient:
    """Hindsight memory API client."""

    def __init__(
        self,
        hass: HomeAssistant,
        host: str,
        api_key: str | None = None,
    ) -> None:
        """Initialize the Hindsight client."""
        self._hass = hass
        self._host = host
        self._api_key = api_key
        self._client: Any = None

    async def _ensure_client(self) -> aiohttp.ClientSession:
        """Create the hindsight client if not already created.

        Injects Home Assistant's aiohttp ClientSession into the
        hindsight client's REST layer so all requests run on the
        main event loop instead of a separate isolated loop.
        """
        if self._client is None:
            hind_class = Hindsight
            if hind_class is None:
                hind_mod = sys.modules.get("hindsight_client")
                if hind_mod is not None:
                    hind_class = getattr(hind_mod, "Hindsight", None)

            if hind_class is None:
                LOGGER.warning(
                    "hindsight-client not installed; memory operations "
                    "will be skipped. Install with: pip install hindsight-client"
                )
                raise HindsightError("hindsight-client is not installed")

            host = self._host
            if not host.startswith("http://") and not host.startswith("https://"):
                host = f"http://{host}"
            kwargs: dict[str, Any] = {
                "base_url": host,
            }
            if self._api_key:
                kwargs["api_key"] = self._api_key
            try:
                self._client = hind_class(**kwargs)
            except Exception as err:
                LOGGER.warning("Failed to initialize Hindsight client: %s", err)
                raise HindsightError(
                    f"Failed to initialize Hindsight client: {err}"
                ) from err

            # Inject Home Assistant's aiohttp session into the REST client
            # so the ClientSession is created on the main event loop
            rest = self._client._api_client.rest_client
            rest._pool_manager = async_get_clientsession(self._hass)

        return self._client



    async def ensure_bank(self, bank_id: str) -> None:
        """Ensure the memory bank exists, creating it if necessary."""
        client = await self._ensure_client()
        try:
            await client.banks.create(bank_id=bank_id)
            LOGGER.debug("Hindsight memory bank created: %s", bank_id)
        except HindsightError:
            raise
        except Exception as err:
            # Bank may already exist; that's fine
            LOGGER.debug("Hindsight bank '%s' creation skipped: %s", bank_id, err)

    async def recall(
        self,
        bank_id: str,
        query: str,
        budget: str = "mid",
        max_tokens: int = 4096,
        timeout: int | None = None,
    ) -> list[str]:
        """Recall relevant memories from the Hindsight bank."""
        client = await self._ensure_client()
        try:
            LOGGER.debug("Hindsight recall: bank_id=%r, query=%r, budget=%r, max_tokens=%r", bank_id, query, budget, max_tokens)
            coro = client.arecall(
                bank_id, query, budget=budget, max_tokens=max_tokens
            )
            if timeout is not None:
                coro = asyncio.wait_for(coro, timeout=timeout / 1000)
            response = await coro
            return [result.text for result in response.results]
        except asyncio.TimeoutError:
            LOGGER.debug("Hindsight recall timed out after %.1fms", timeout)
            return []
        except HindsightError:
            raise
        except Exception as err:
            LOGGER.warning("Hindsight recall failed: %s", err)
            LOGGER.debug("Hindsight recall error details: %s", repr(err))
            return []

    async def retain(
        self,
        bank_id: str,
        content: str,
        *,
        context: str | None = None,
        document_id: str | None = None,
        update_mode: str = "replace",
        tags: list[str] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> None:
        """Retain content into the Hindsight bank."""
        client = await self._ensure_client()
        try:
            kwargs: dict[str, Any] = {
                "content": content,
            }
            if context:
                kwargs["context"] = context
            if document_id:
                kwargs["document_id"] = document_id
            if update_mode == "append":
                kwargs["update_mode"] = "append"
            if tags:
                kwargs["tags"] = tags
            if metadata:
                kwargs["metadata"] = metadata

            await client.aretain(bank_id, retain_async=True, **kwargs)
        except HindsightError:
            raise
        except Exception as err:
            LOGGER.warning("Hindsight retain failed: %s", err)
            raise HindsightError(f"Failed to retain to Hindsight: {err}") from err

    async def retain_batch(
        self,
        bank_id: str,
        items: list[dict[str, Any]],
        document_id: str | None = None,
        update_mode: str = "replace",
        tags: list[str] | None = None,
    ) -> None:
        """Retain multiple items into the Hindsight bank."""
        client = await self._ensure_client()
        try:
            kwargs: dict[str, Any] = {}
            if document_id:
                kwargs["document_id"] = document_id
            if update_mode == "append":
                kwargs["update_mode"] = "append"
            if tags:
                kwargs["tags"] = tags

            await client.aretain_batch(bank_id, items, **kwargs)
        except HindsightError:
            raise
        except Exception as err:
            LOGGER.warning("Hindsight batch retain failed: %s", err)
            raise HindsightError(f"Failed to batch retain to Hindsight: {err}") from err
