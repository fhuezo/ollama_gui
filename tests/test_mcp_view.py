"""Unit and GUI smoke tests for MCPView and OllamaGUI MCP sidebar integration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import customtkinter as ctk

from ollama_gui.app import OllamaGUI
from ollama_gui.services import mcp_manager as mcp_mod
from ollama_gui.services.mcp_manager import MCPManager
from ollama_gui.utils import config
from ollama_gui.views.mcp_view import MCPView


class _IsolatedEnvMixin:
    """Redirect config and MCP config paths to a temporary directory."""

    def _setup_isolated_dir(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp_dir = Path(self._tmp.name)

        self._orig_config_dir = config._CONFIG_DIR
        self._orig_config_file = config._CONFIG_FILE
        self._orig_config_cache = config._config
        self._orig_mcp_default = mcp_mod.DEFAULT_CONFIG_PATH

        config._CONFIG_DIR = tmp_dir
        config._CONFIG_FILE = tmp_dir / "config.json"
        config._config = None
        mcp_mod.DEFAULT_CONFIG_PATH = tmp_dir / "mcp_servers.json"

    def _teardown_isolated_dir(self) -> None:
        config._CONFIG_DIR = self._orig_config_dir
        config._CONFIG_FILE = self._orig_config_file
        config._config = self._orig_config_cache
        mcp_mod.DEFAULT_CONFIG_PATH = self._orig_mcp_default
        self._tmp.cleanup()


class TestMCPView(unittest.TestCase, _IsolatedEnvMixin):
    """Tests for standalone MCPView mounting, presets, refresh, and removal."""

    def setUp(self) -> None:
        self._setup_isolated_dir()
        self.root = ctk.CTk()
        self.root.withdraw()

    def tearDown(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass
        self._teardown_isolated_dir()

    def test_mcp_view_mount_add_preset_refresh_and_remove(self) -> None:
        mcp = MCPManager(config_path=mcp_mod.DEFAULT_CONFIG_PATH)

        class _DummyApp:
            mcp_manager = mcp

        view = MCPView(self.root, app=_DummyApp())
        view.pack(fill="both", expand=True)
        self.root.update()

        self.assertEqual(mcp.list_servers(), [])

        # Add a preset server via view handler
        view._on_preset_selected("fetch")
        self.root.update()

        servers = mcp.list_servers()
        self.assertEqual(len(servers), 1)
        self.assertEqual(servers[0].name, "fetch")

        # Refresh explicitly
        view.refresh()
        self.root.update()
        self.assertGreaterEqual(len(view._list_frame.winfo_children()), 1)

        # Remove server via view handler
        view._on_remove_server("fetch")
        self.root.update()
        self.assertEqual(mcp.list_servers(), [])


class TestOllamaGUIMCPRouting(unittest.TestCase, _IsolatedEnvMixin):
    """Smoke tests for OllamaGUI MCP sidebar registration, navigation, and cleanup."""

    def setUp(self) -> None:
        self._setup_isolated_dir()

    def tearDown(self) -> None:
        self._teardown_isolated_dir()

    def test_app_registers_and_navigates_to_mcp(self) -> None:
        with patch.object(OllamaGUI, "_on_status_update", lambda self, status: None):
            app = OllamaGUI()
            try:
                app.withdraw()
                app.update()

                self.assertTrue(hasattr(app, "mcp_manager"))
                self.assertIsInstance(app.mcp_manager, MCPManager)
                self.assertEqual(app.mcp_manager.config_path, mcp_mod.DEFAULT_CONFIG_PATH)
                self.assertIn("MCP", app._views)
                self.assertIsInstance(app._views["MCP"], MCPView)
                self.assertIn("MCP", app._sidebar._nav_buttons)

                app.navigate("MCP")
                app.update()
                self.assertEqual(app._current_view, "MCP")
            finally:
                app._on_close()


if __name__ == "__main__":
    unittest.main()
