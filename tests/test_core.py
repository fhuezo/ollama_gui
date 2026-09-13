"""Core unit tests for Ollama GUI models, services, and configuration."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from ollama_gui.models.data_models import LocalModel, ModelDetails, ServerStatus
from ollama_gui.services.ollama_client import OllamaClient, OllamaError
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import config


class TestConfig(unittest.TestCase):
    """Test configuration management and nickname/context persistence."""

    def test_nickname_persistence(self) -> None:
        model_name = "test/mock-model:q4"
        test_nick = "Mock Specialist"

        config.set_nickname(model_name, test_nick)
        self.assertEqual(config.get_nickname(model_name), test_nick)

        # Clear nickname
        config.set_nickname(model_name, "")
        self.assertEqual(config.get_nickname(model_name), "")

    def test_context_window_persistence(self) -> None:
        model_name = "test/mock-model:q4"
        test_ctx = 32768

        config.set_model_context(model_name, test_ctx)
        self.assertEqual(config.get_model_context(model_name), test_ctx)

        # Default fallback
        self.assertEqual(config.get_model_context("unknown-model", default=8192), 8192)


class TestDataModels(unittest.TestCase):
    """Test dataclass definitions and default values."""

    def test_local_model_defaults(self) -> None:
        model = LocalModel(
            name="llama3.2:latest",
            size=4000000000,
            size_display="4.0 GB",
            digest="abc123def456",
            modified_at="2026-09-12T00:00:00Z",
        )
        self.assertEqual(model.name, "llama3.2:latest")
        self.assertFalse(model.is_running)
        self.assertEqual(model.nickname, "")
        self.assertIsNone(model.active_context_length)
        self.assertIsNone(model.max_context_length)
        self.assertEqual(model.capabilities, [])

    def test_model_details(self) -> None:
        details = ModelDetails(
            name="qwen2.5:7b",
            family="qwen2",
            parameter_size="7.6B",
            quantization="Q4_K_M",
            context_length=32768,
        )
        self.assertEqual(details.context_length, 32768)
        self.assertEqual(details.family, "qwen2")


class TestModelManager(unittest.TestCase):
    """Test higher-level model manager logic and metadata enrichment."""

    @patch("ollama_gui.services.ollama_client.OllamaClient")
    def test_refresh_models_enrichment(self, mock_client_cls: MagicMock) -> None:
        mock_client = mock_client_cls.return_value
        mock_client.list_models.return_value = [
            {
                "name": "mock:latest",
                "size": 5000000000,
                "digest": "1234567890abcdef",
                "modified_at": "2026-09-12T00:00:00Z",
                "details": {
                    "family": "llama",
                    "parameter_size": "8B",
                    "quantization_level": "Q4_0",
                    "context_length": 131072,
                },
                "capabilities": ["completion", "tools"],
            }
        ]
        mock_client.list_running.return_value = [
            {
                "name": "mock:latest",
                "size_vram": 5000000000,
                "size": 5000000000,
                "context_length": 65536,
            }
        ]

        manager = ModelManager(client=mock_client)
        models = manager.refresh_models()

        self.assertEqual(len(models), 1)
        model = models[0]
        self.assertEqual(model.name, "mock:latest")
        self.assertTrue(model.is_running)
        self.assertEqual(model.active_context_length, 65536)
        self.assertEqual(model.max_context_length, 131072)
        self.assertEqual(model.parameter_size, "8B")
        self.assertEqual(model.processor, "100% GPU")
        self.assertIn("tools", model.capabilities)


if __name__ == "__main__":
    unittest.main()
