"""Tests for Hindsight memory client integration.

These tests can run without Home Assistant or hindsight-client installed,
using importlib to load the module directly and mocking dependencies.
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch


def _load_hindsight_module():
    """Load the hindsight module directly, bypassing __init__.py."""
    import importlib.util

    sys.modules["homeassistant"] = MagicMock()
    sys.modules["homeassistant.core"] = MagicMock()
    sys.modules["homeassistant.helpers"] = MagicMock()
    sys.modules["homeassistant.helpers.aiohttp_client"] = MagicMock()
    sys.modules["aiohttp"] = MagicMock()

    spec = importlib.util.spec_from_file_location(
        "hindsight",
        "custom_components/local_openai/hindsight.py",
    )
    mod = importlib.util.module_from_spec(spec)
    fake_logger = MagicMock()
    fake_logger.warning = MagicMock()
    sys.modules["custom_components.local_openai"] = MagicMock()
    sys.modules["custom_components.local_openai"].LOGGER = fake_logger
    spec.loader.exec_module(mod)
    return mod


class TestHindsightClient(unittest.TestCase):
    """Test the HindsightClient wrapper."""

    @classmethod
    def setUpClass(cls):
        cls.hindsight_mod = _load_hindsight_module()

    def _make_hass(self, executor_fn=None):
        """Create a minimal HomeAssistant mock.

        Args:
            executor_fn: Callable(fn, args, kwargs) -> result for
                async_add_executor_job. Returns an awaitable coroutine.
        """
        hass = MagicMock()
        loop_mock = MagicMock()
        hass.async_get_loop = MagicMock(return_value=loop_mock)

        def executor_side_effect(fn, *args, **kwargs):
            if fn is asyncio.run or (callable(fn) and getattr(fn, '__name__', None) == '_run_in_isolated_loop'):
                coro_factory = args[0] if args else (lambda: None)
                coro = coro_factory()
                if asyncio.iscoroutine(coro):
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                        future = pool.submit(asyncio.run, coro)
                        result = future.result()
                else:
                    result = coro
            elif executor_fn is not None:
                result = executor_fn(fn, args, kwargs)
            elif callable(fn):
                result = fn(*args, **kwargs)
            else:
                result = fn
            async def _coro():
                return result
            return _coro()

        hass.async_add_executor_job = MagicMock(side_effect=executor_side_effect)
        return hass

    def _make_client(self, hass=None):
        if hass is None:
            hass = self._make_hass()
        return self.hindsight_mod.HindsightClient(
            hass=hass,
            host="http://localhost:8888",
            api_key="test-key",
        )

    async def _run(self, coro):
        """Helper to run a coroutine."""
        return await coro

    # -- Import and initialization tests --

    def test_module_loads(self):
        self.assertIsNotNone(self.hindsight_mod.HindsightClient)
        self.assertIsNotNone(self.hindsight_mod.HindsightError)

    def test_lazy_initialization(self):
        mock_cls = MagicMock()
        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=mock_cls)}):
            client = self._make_client()
            mock_cls.assert_not_called()
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            mock_cls.assert_called_once()

    def test_initialization_no_api_key(self):
        mock_cls = MagicMock()
        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=mock_cls)}):
            hass = self._make_hass()
            client = self.hindsight_mod.HindsightClient(
                hass=hass, host="http://localhost:8888",
            )
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            _, kwargs = mock_cls.call_args
            self.assertEqual(kwargs["base_url"], "http://localhost:8888")
            self.assertNotIn("api_key", kwargs)

    def test_initialization_with_api_key(self):
        mock_cls = MagicMock()
        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=mock_cls)}):
            client = self._make_client()
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            _, kwargs = mock_cls.call_args
            self.assertEqual(kwargs["api_key"], "test-key")

    def test_missing_library_raises_error(self):
        client = self._make_client()
        with patch.dict("sys.modules", {"hindsight_client": None}):
            with self.assertRaises(self.hindsight_mod.HindsightError) as ctx:
                asyncio.get_event_loop().run_until_complete(client._ensure_client())
            self.assertIn("hindsight-client", str(ctx.exception))

    # -- Recall tests --

    def test_recall_returns_text_list(self):
        mock_result = MagicMock()
        mock_result.text = "Alice works at Google"
        mock_response = SimpleNamespace(results=[mock_result])

        async def mock_arecall(*a, **k):
            return mock_response

        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=MagicMock())}):
            client = self._make_client()
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            client._client.arecall = mock_arecall
            result = asyncio.get_event_loop().run_until_complete(
                client.recall(bank_id="test-bank", query="What does Alice do?")
            )
            self.assertEqual(result, ["Alice works at Google"])

    def test_recall_empty_results(self):
        mock_response = SimpleNamespace(results=[])

        async def mock_arecall(*a, **k):
            return mock_response

        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=MagicMock())}):
            client = self._make_client()
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            client._client.arecall = mock_arecall
            result = asyncio.get_event_loop().run_until_complete(
                client.recall(bank_id="test-bank", query="obscure")
            )
            self.assertEqual(result, [])

    def test_recall_error_returns_empty(self):
        async def raise_err(*a, **k):
            raise Exception("Network error")

        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=MagicMock())}):
            client = self._make_client()
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            client._client.arecall = AsyncMock(return_value=raise_err())
            result = asyncio.get_event_loop().run_until_complete(
                client.recall(bank_id="test-bank", query="test")
            )
            self.assertEqual(result, [])

    def test_recall_passes_options(self):
        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=MagicMock())}):
            client = self._make_client(self._make_hass(
                executor_fn=lambda fn, args, kwargs: fn(*args)
            ))
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            client._client.arecall = AsyncMock()
            asyncio.get_event_loop().run_until_complete(
                client.recall(
                    bank_id="test-bank",
                    query="test",
                    budget="high",
                    max_tokens=2048,
                )
            )
            call_kwargs = client._client.arecall.call_args.kwargs
            self.assertEqual(call_kwargs["budget"], "high")
            self.assertEqual(call_kwargs["max_tokens"], 2048)

    # -- Retain tests --

    def test_retain_basic(self):
        """Test basic retain operation."""
        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=MagicMock())}):
            client = self._make_client(self._make_hass(
                executor_fn=lambda fn, args, kwargs: fn(*args)
            ))
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            client._client.aretain = AsyncMock()
            asyncio.get_event_loop().run_until_complete(
                client.retain(
                    bank_id="test-bank",
                    content="Test content",
                    context="test context",
                    document_id="doc-1",
                    tags=["user:alice"],
                )
            )
            kwargs = client._client.aretain.call_args.kwargs
            self.assertEqual(kwargs["content"], "Test content")
            self.assertEqual(kwargs["context"], "test context")
            self.assertEqual(kwargs["document_id"], "doc-1")
            self.assertEqual(kwargs["tags"], ["user:alice"])

    def test_retain_append_mode(self):
        """Test retain with append update mode."""
        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=MagicMock())}):
            client = self._make_client(self._make_hass(
                executor_fn=lambda fn, args, kwargs: fn(*args)
            ))
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            client._client.aretain = AsyncMock()
            asyncio.get_event_loop().run_until_complete(
                client.retain(
                    bank_id="test-bank",
                    content="New message",
                    update_mode="append",
                )
            )
            kwargs = client._client.aretain.call_args.kwargs
            self.assertEqual(kwargs["update_mode"], "append")

    def test_retain_default_replace_mode(self):
        """Test retain defaults to replace mode (update_mode not passed)."""
        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=MagicMock())}):
            client = self._make_client(self._make_hass(
                executor_fn=lambda fn, args, kwargs: fn(*args)
            ))
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            client._client.aretain = AsyncMock()
            asyncio.get_event_loop().run_until_complete(
                client.retain(bank_id="test-bank", content="Test content")
            )
            kwargs = client._client.aretain.call_args.kwargs
            self.assertNotIn("update_mode", kwargs)

    def test_retain_error_raises(self):
        """Test retain raises HindsightError on failure."""
        async def raise_err(*a, **k):
            raise Exception("API error")

        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=MagicMock())}):
            client = self._make_client()
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            client._hass.async_add_executor_job = MagicMock(return_value=raise_err())
            with self.assertRaises(self.hindsight_mod.HindsightError):
                asyncio.get_event_loop().run_until_complete(
                    client.retain(bank_id="test-bank", content="Test")
                )

    # -- Batch retain tests --

    def test_retain_batch(self):
        """Test batch retain operation."""
        items = [{"content": "Fact 1"}, {"content": "Fact 2"}]
        with patch.dict("sys.modules", {"hindsight_client": MagicMock(Hindsight=MagicMock())}):
            client = self._make_client(self._make_hass(
                executor_fn=lambda fn, args, kwargs: fn(*args)
            ))
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            client._client.aretain_batch = AsyncMock()
            asyncio.get_event_loop().run_until_complete(
                client.retain_batch(
                    bank_id="test-bank",
                    items=items,
                    document_id="doc-1",
                    tags=["user:alice"],
                )
            )
            call_args = client._client.aretain_batch.call_args.args
            call_kwargs = client._client.aretain_batch.call_args.kwargs
            self.assertEqual(len(call_args[1]), 2)  # items list
            self.assertEqual(call_kwargs["document_id"], "doc-1")
            self.assertEqual(call_kwargs["tags"], ["user:alice"])


    # -- Bank management tests --

    def test_ensure_bank_creates_new(self):
        """Test ensure_bank creates bank when it doesn't exist."""
        mock_instance = MagicMock()
        mock_instance.banks.create = MagicMock()
        mock_lib = MagicMock(Hindsight=MagicMock(return_value=mock_instance))

        with patch.dict("sys.modules", {"hindsight_client": mock_lib}):
            client = self._make_client(self._make_hass(
                executor_fn=lambda fn, args, kwargs: fn(*args, **kwargs)
            ))
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            asyncio.get_event_loop().run_until_complete(client.ensure_bank("test-bank"))
            mock_instance.banks.create.assert_called_once()

    def test_ensure_bank_skips_existing(self):
        """Test ensure_bank does not fail when bank already exists."""
        mock_instance = MagicMock()
        mock_instance.banks.create = MagicMock(side_effect=Exception("Already exists"))
        mock_lib = MagicMock(Hindsight=MagicMock(return_value=mock_instance))

        with patch.dict("sys.modules", {"hindsight_client": mock_lib}):
            client = self._make_client(self._make_hass(
                executor_fn=lambda fn, args, kwargs: fn(*args, **kwargs)
            ))
            asyncio.get_event_loop().run_until_complete(client._ensure_client())
            # Should not raise — existing bank is fine
            asyncio.get_event_loop().run_until_complete(client.ensure_bank("test-bank"))
            mock_instance.banks.create.assert_called_once()



if __name__ == "__main__":
    unittest.main()
