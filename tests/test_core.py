"""Core unit tests for Ollama GUI models, services, configuration, utilities, and GUI lifecycle."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest

try:
    import tkinter as tk
except Exception:
    tk = None  # type: ignore[assignment]
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from ollama_gui.models.data_models import LocalModel, ModelDetails
from ollama_gui.services.model_manager import ModelManager, prepare_effort_overrides
from ollama_gui.services.ollama_client import OllamaClient, parse_modelfile_to_payload
from ollama_gui.utils import config, formatting, hardware, theme


class TestConfig(unittest.TestCase):
    """Test configuration management, model configs, and workspace profiles in isolation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_dir = config._CONFIG_DIR
        self._orig_file = config._CONFIG_FILE
        self._orig_cache = config._config
        config._CONFIG_DIR = Path(self._tmp.name)
        config._CONFIG_FILE = Path(self._tmp.name) / "config.json"
        config._config = None

    def tearDown(self) -> None:
        config._CONFIG_DIR = self._orig_dir
        config._CONFIG_FILE = self._orig_file
        config._config = self._orig_cache
        self._tmp.cleanup()

    def test_nickname_persistence(self) -> None:
        model_name = "test/mock-model:q4"
        test_nick = "Mock Specialist"

        config.set_nickname(model_name, test_nick)
        self.assertEqual(config.get_nickname(model_name), test_nick)

        config.set_nickname(model_name, "")
        self.assertEqual(config.get_nickname(model_name), "")

    def test_context_window_persistence(self) -> None:
        model_name = "test/mock-model:q4"
        test_ctx = 32768

        config.set_model_context(model_name, test_ctx)
        self.assertEqual(config.get_model_context(model_name), test_ctx)
        self.assertEqual(config.get_model_context("unknown-model", default=8192), 8192)

    def test_model_config_crud(self) -> None:
        model_name = "qwen3:8b"
        config.set_model_config(
            model_name,
            {"num_ctx": 16384, "temperature": 0.2, "think": "off", "keep_alive": "4h"},
        )
        loaded = config.get_model_config(model_name)
        self.assertEqual(loaded["num_ctx"], 16384)
        self.assertEqual(loaded["think"], "off")
        self.assertEqual(config.get_model_context(model_name), 16384)

        config.update_model_config(model_name, {"think": "high", "temperature": None})
        updated = config.get_model_config(model_name)
        self.assertEqual(updated["think"], "high")
        self.assertNotIn("temperature", updated)

    def test_profiles_crud(self) -> None:
        prof = {
            "models": [{"name": "qwen3:8b", "num_ctx": 32768, "keep_alive": "1h", "think": "off"}],
            "unload_others": True,
        }
        config.save_profile("VSCode Daily", prof)
        config.save({"startup_profile": "VSCode Daily"})
        profiles = config.get_profiles()
        self.assertIn("VSCode Daily", profiles)
        self.assertTrue(profiles["VSCode Daily"]["unload_others"])

        config.delete_profile("VSCode Daily")
        self.assertNotIn("VSCode Daily", config.get_profiles())
        self.assertEqual(config.get("startup_profile"), "")

    def test_favorites_last_used_and_cleanup(self) -> None:
        m = "qwen4-35b-a3b-ista:iq3_xxs"
        self.assertFalse(config.is_favorite(m))
        self.assertTrue(config.toggle_favorite(m))
        self.assertTrue(config.is_favorite(m))
        self.assertEqual(config.get_favorites(), [m])
        self.assertFalse(config.toggle_favorite(m))
        self.assertEqual(config.get_favorites(), [])

        config.toggle_favorite(m)
        ts1 = config.record_model_used(m)
        self.assertTrue(ts1)
        self.assertEqual(config.get_model_last_used(m), ts1)

        # Throttled call within min_interval_seconds keeps original timestamp
        with patch("ollama_gui.utils.config.save") as mock_save:
            config.record_models_used([m], min_interval_seconds=3600)
            mock_save.assert_not_called()

        config.cleanup_deleted_model(m)
        self.assertFalse(config.is_favorite(m))
        self.assertEqual(config.get_model_last_used(m), "")

    def test_brainstorm_defaults_and_persistence(self) -> None:
        self.assertEqual(config.get("brainstorm_whisper_model"), "small.en")
        self.assertEqual(config.get("brainstorm_kokoro_voice"), "af_heart")
        self.assertEqual(config.get("brainstorm_hotkey"), "Ctrl+Alt+Space")
        self.assertEqual(config.get("brainstorm_effort"), "Off")
        config.save({"brainstorm_whisper_model": "base.en", "brainstorm_speed": 1.2})
        self.assertEqual(config.get("brainstorm_whisper_model"), "base.en")
        self.assertEqual(config.get("brainstorm_speed"), 1.2)
        self.assertEqual(config.get("web_search_provider"), "Auto (Free)")
        self.assertEqual(config.get("web_search_api_key"), "")
        self.assertEqual(config.get("brainstorm_temperature"), "")
        self.assertIs(config.get("brainstorm_smart_turn"), True)

        config._CONFIG_FILE.write_text(
            json.dumps({
                "web_search_provider": 123,
                "web_search_api_key": None,
                "brainstorm_temperature": 0.4,
                "brainstorm_smart_turn": False,
            }),
            encoding="utf-8",
        )
        config._config = None
        loaded = config.load()
        self.assertEqual(loaded["web_search_provider"], "Auto (Free)")
        self.assertEqual(loaded["web_search_api_key"], "")
        self.assertEqual(loaded["brainstorm_temperature"], "0.4")
        self.assertIs(loaded["brainstorm_smart_turn"], False)

        config._CONFIG_FILE.write_text(
            json.dumps({"brainstorm_temperature": ["bad"], "brainstorm_smart_turn": "false"}),
            encoding="utf-8",
        )
        config._config = None
        loaded_bad = config.load()
        self.assertEqual(loaded_bad["brainstorm_temperature"], "")
        self.assertIs(loaded_bad["brainstorm_smart_turn"], True)

    def test_minimize_to_tray_default_and_manager(self) -> None:
        from ollama_gui.utils.tray import SystemTrayManager

        self.assertTrue(config.get("minimize_to_tray"))
        config.save({"minimize_to_tray": False})
        self.assertFalse(config.get("minimize_to_tray"))

        mgr = SystemTrayManager(on_open=lambda: None)
        self.assertFalse(mgr.is_running)
        mgr.stop()  # safe no-op when never started

    def test_disable_mmap_default_persistence_and_normalization(self) -> None:
        self.assertEqual(config.get("disable_mmap"), sys.platform == "win32")

        config.save({"disable_mmap": False})
        config._config = None
        self.assertIs(config.get("disable_mmap"), False)

        config.save({"disable_mmap": True})
        config._config = None
        self.assertIs(config.get("disable_mmap"), True)

        for bad_val in ("yes", 1, None, ["bad"]):
            config._CONFIG_FILE.write_text(json.dumps({"disable_mmap": bad_val}), encoding="utf-8")
            config._config = None
            loaded = config.load()
            self.assertIs(loaded["disable_mmap"], sys.platform == "win32")


class TestFormattingAndHardware(unittest.TestCase):
    """Test formatting helpers, VRAM estimator, Modelfile parameter parser, and GPU probe."""

    def test_format_ctx_short(self) -> None:
        self.assertEqual(formatting.format_ctx_short(None), "")
        self.assertEqual(formatting.format_ctx_short(512), "512")
        self.assertEqual(formatting.format_ctx_short(8192), "8k")
        self.assertEqual(formatting.format_ctx_short(6000), "5.9k")

    def test_format_time_until(self) -> None:
        self.assertEqual(formatting.format_time_until(None), "—")
        self.assertEqual(formatting.format_time_until("2399-01-01T00:00:00Z"), "Indefinite")
        future = (datetime.now(timezone.utc) + timedelta(minutes=45, seconds=10)).isoformat()
        res = formatting.format_time_until(future)
        self.assertTrue(res.startswith("in 4"))

    def test_estimate_vram_bytes(self) -> None:
        base = 5 * 1024**3
        est_8k = formatting.estimate_vram_bytes(base, 8192, "8B")
        est_32k = formatting.estimate_vram_bytes(base, 32768, "8B")
        self.assertGreater(est_8k, base)
        self.assertGreater(est_32k, est_8k)

        # 26.9B / 11.8 GiB model realistic GQA bounds (~12.9 GB at 8k, ~22.9 GB at 120k)
        qwen_27b_bytes = int(11.8 * 1024**3)
        est_27b_8k = formatting.estimate_vram_bytes(qwen_27b_bytes, 8192, "26.9B")
        est_27b_120k = formatting.estimate_vram_bytes(qwen_27b_bytes, 122880, "26.9B")
        self.assertGreaterEqual(est_27b_8k, int(12.0 * 1024**3))
        self.assertLessEqual(est_27b_8k, int(14.5 * 1024**3))
        self.assertGreaterEqual(est_27b_120k, int(20.0 * 1024**3))
        self.assertLessEqual(est_27b_120k, int(26.0 * 1024**3))

    def test_compute_kv_bytes_per_token(self) -> None:
        # Standard GQA model (e.g. 64 blocks, 4 KV heads, 128 key/val dim -> 64*4*256*2 = 131,072 B/tok)
        gqa_info = {
            "qwen3.block_count": 64,
            "qwen3.attention.head_count_kv": 4,
            "qwen3.attention.key_length": 128,
            "qwen3.attention.value_length": 128,
        }
        self.assertEqual(formatting.compute_kv_bytes_per_token(gqa_info), 131072)

        # Hybrid attention model (e.g. 64 blocks, full_attention_interval=4 -> 16 full attn layers, 4 KV heads, 256 dim -> 16*4*512*2 = 65,536 B/tok)
        hybrid_info = {
            "qwen35.block_count": 64,
            "qwen35.full_attention_interval": 4,
            "qwen35.attention.head_count_kv": 4,
            "qwen35.attention.key_length": 256,
            "qwen35.attention.value_length": 256,
        }
        self.assertEqual(formatting.compute_kv_bytes_per_token(hybrid_info), 65536)
        self.assertIsNone(formatting.compute_kv_bytes_per_token({}))

    def test_cpu_resident_embeddings_and_vram_estimate(self) -> None:
        self.assertTrue(formatting.has_cpu_resident_embeddings({"qwen4exp.ple.head_vocab_sizes": [1000]}))
        self.assertTrue(formatting.has_cpu_resident_embeddings({"qwen4exp.embedding_length_per_layer_input": 128}))
        self.assertFalse(formatting.has_cpu_resident_embeddings({"gemma4.embedding_length_per_layer_input": 0}))
        self.assertFalse(formatting.has_cpu_resident_embeddings({"qwen4exp.ple.head_vocab_sizes": []}))
        self.assertFalse(formatting.has_cpu_resident_embeddings({"qwen3.block_count": 64}))
        self.assertFalse(formatting.has_cpu_resident_embeddings(None))

    def test_kv_cache_type_and_sliding_window_profile(self) -> None:
        self.assertEqual(formatting.get_kv_cache_bytes_per_elem("f16"), 2.0)
        self.assertEqual(formatting.get_kv_cache_bytes_per_elem("q8_0"), 34.0 / 32.0)
        self.assertEqual(formatting.get_kv_cache_bytes_per_elem("q4_0"), 18.0 / 32.0)

        # Gemma 4 26B-A4B: 30 blocks, 25 SWA (window=1024, 8 kv heads, 256 dim), 5 full (2 kv heads, 512 dim)
        gemma_info = {
            "gemma4.block_count": 30,
            "gemma4.attention.head_count_kv": [8, 8, 8, 8, 8, 2] * 5,
            "gemma4.attention.key_length": 512,
            "gemma4.attention.value_length": 512,
            "gemma4.attention.key_length_swa": 256,
            "gemma4.attention.value_length_swa": 256,
            "gemma4.attention.sliding_window": 1024,
            "gemma4.attention.sliding_window_pattern": [True, True, True, True, True, False] * 5,
        }
        prof_gemma = formatting.compute_kv_cache_profile(gemma_info, bytes_per_elem=34.0 / 32.0)
        self.assertIsNotNone(prof_gemma)
        gemma_bytes = int(14.4 * 1024**3)
        est_gemma = formatting.estimate_vram_bytes(gemma_bytes, 32768, "25.2B", kv_cache_profile=prof_gemma)
        # Should stay around ~15-16 GB (NOT ~28 GB from charging full 32k to SWA layers!)
        self.assertGreaterEqual(est_gemma, int(14.8 * 1024**3))
        self.assertLessEqual(est_gemma, int(16.5 * 1024**3))

        # Muse-Glimmer-1.5: 52 blocks, 39 SWA (window=2048), 13 full, 2 kv heads, 128 dim, q8_0
        glimmer_info = {
            "muse-glimmer.block_count": 52,
            "muse-glimmer.attention.head_count_kv": 2,
            "muse-glimmer.attention.key_length": 128,
            "muse-glimmer.attention.value_length": 128,
            "muse-glimmer.attention.sliding_window": 2048,
            "muse-glimmer.attention.sliding_window_pattern": [True, True, True, False] * 13,
        }
        prof_glimmer = formatting.compute_kv_cache_profile(glimmer_info, bytes_per_elem=34.0 / 32.0)
        self.assertIsNotNone(prof_glimmer)
        glimmer_bytes = int(13.7 * 1024**3)
        est_glimmer = formatting.estimate_vram_bytes(glimmer_bytes, 49152, "27.9B", kv_cache_profile=prof_glimmer)
        self.assertGreaterEqual(est_glimmer, int(14.0 * 1024**3))
        self.assertLessEqual(est_glimmer, int(15.2 * 1024**3))

    def test_ple_tensor_bytes_and_qwen4_estimate(self) -> None:

        bf16_tensors = [
            {"name": "per_layer_token_embd.weight", "type": "BF16", "shape": [128, 160003584]},
            {"name": "output.weight", "type": "Q6_K", "shape": [2048, 248320]},
        ]
        self.assertEqual(formatting.compute_cpu_resident_bytes(bf16_tensors), 40_960_917_504)

        q5_tensors = [
            {"name": "per_layer_token_embd.weight", "type": "Q5_0", "shape": [128, 160003584]},
            {"name": "bad", "type": "Q5_0", "shape": []},
        ]
        self.assertEqual(formatting.compute_cpu_resident_bytes(q5_tensors), 14_080_315_392)
        self.assertEqual(formatting.compute_cpu_resident_bytes(None), 0)

        # Qwen4-35B-A3B IQ3_XXS (~57.4 GB total on disk, ~40.96 GB PLE in CPU RAM, ~20,480 B/tok KV)
        total_bytes = 57_401_653_888
        est_32k = formatting.estimate_vram_bytes(
            total_bytes,
            32768,
            "56.4B",
            kv_bytes_per_token=20480,
            cpu_resident_bytes=40_960_917_504,
        )
        self.assertGreaterEqual(est_32k, int(15.0 * 1024**3))
        self.assertLessEqual(est_32k, int(17.5 * 1024**3))

    def test_parse_modelfile_parameters(self) -> None:
        raw = 'temperature 0.25\nnum_ctx 16384\nstop "<|im_end|>"\nstop "USER:"\n'
        parsed = formatting.parse_modelfile_parameters(raw)
        self.assertEqual(parsed["temperature"], 0.25)
        self.assertEqual(parsed["num_ctx"], 16384)
        self.assertEqual(parsed["stop"], ["<|im_end|>", "USER:"])

    def test_gpu_info_fallback_and_parse(self) -> None:
        with patch.object(hardware, "_NVIDIA_SMI_CHECKED", True), patch.object(hardware, "_NVIDIA_SMI_PATH", None):
            self.assertEqual(hardware.get_gpu_info(), [])

        mock_proc = MagicMock(returncode=0, stdout="NVIDIA GeForce RTX 4090, 4096, 24576\n")
        with (
            patch.object(hardware, "_NVIDIA_SMI_CHECKED", True),
            patch.object(hardware, "_NVIDIA_SMI_PATH", "nvidia-smi"),
            patch("ollama_gui.utils.hardware.subprocess.run", return_value=mock_proc),
        ):
            gpus = hardware.get_gpu_info()
            self.assertEqual(len(gpus), 1)
            self.assertEqual(gpus[0].name, "NVIDIA GeForce RTX 4090")
            self.assertEqual(gpus[0].vram_used_mb, 4096)
            self.assertEqual(gpus[0].vram_total_mb, 24576)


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

    def test_model_card_copy_name(self) -> None:
        import customtkinter as ctk
        from ollama_gui.views.components.model_card import ModelCard, _get_model_icon

        vision_model = LocalModel(
            name="robit/inkling-2-mini:orin-iq4-xs",
            size=1000,
            size_display="1.0 GB",
            digest="abc",
            modified_at="",
            capabilities=["vision", "tools", "thinking"],
        )
        sym, _, _ = _get_model_icon(vision_model)
        self.assertNotIn("\ufe0f", sym)

        root = ctk.CTk()
        try:
            model = LocalModel(
                name="hf.co/test/model:Q4_K_M",
                size=1000,
                size_display="1.0 GB",
                digest="abc",
                modified_at="",
            )
            card = ModelCard(root, model=model)
            self.assertEqual(card._copy_btn.cget("text"), "")
            self.assertIs(card._copy_btn.cget("image"), card._copy_icon)
            card._copy_model_name()
            self.assertIs(card._copy_btn.cget("image"), card._check_icon)
        finally:
            root.destroy()


class TestOllamaClientAndManager(unittest.TestCase):
    """Test OllamaClient structured /api/create, /api/chat, blob upload, and ModelManager logic."""

    def test_parse_modelfile_to_payload(self) -> None:
        mf = 'FROM qwen3:8b\nPARAMETER num_ctx 32768\nPARAMETER temperature 0.2\nPARAMETER think false\nSYSTEM """\nYou are a coder.\n"""\n'
        payload = parse_modelfile_to_payload("qwen3:coder", mf)
        self.assertEqual(payload["model"], "qwen3:coder")
        self.assertEqual(payload["from"], "qwen3:8b")
        self.assertEqual(payload["parameters"], {"num_ctx": 32768, "temperature": 0.2})
        self.assertEqual(payload["system"], "You are a coder.")
        self.assertNotIn("modelfile", payload)

    def test_create_model_structured_json(self) -> None:
        client = OllamaClient("http://localhost:11434")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.iter_lines.return_value = [json.dumps({"status": "success"}).encode("utf-8")]

        with patch.object(client._session, "post", return_value=mock_resp) as mock_post:
            client.create_model(
                "my-coder:latest",
                from_model="qwen3:8b",
                system="Be concise.",
                parameters={"num_ctx": 16384, "think": "off"},
            )
            sent_json = mock_post.call_args.kwargs["json"]
            self.assertEqual(sent_json["model"], "my-coder:latest")
            self.assertEqual(sent_json["from"], "qwen3:8b")
            self.assertEqual(sent_json["parameters"], {"num_ctx": 16384})
            self.assertNotIn("modelfile", sent_json)

    def test_chat_streaming_thinking_and_stop(self) -> None:
        client = OllamaClient("http://localhost:11434")
        lines = [
            json.dumps({"message": {"thinking": "step 1 "}, "done": False}).encode("utf-8"),
            json.dumps({"message": {"content": "hello"}, "done": False}).encode("utf-8"),
            json.dumps({"message": {"content": " world"}, "done": True, "eval_count": 2}).encode("utf-8"),
        ]
        mock_resp = MagicMock(status_code=200)
        mock_resp.iter_lines.return_value = lines

        with patch.object(client._session, "post", return_value=mock_resp):
            res = client.chat(
                model="qwen3:8b",
                messages=[{"role": "user", "content": "hi"}],
                think=True,
            )
        self.assertEqual(res["thinking"], "step 1 ")
        self.assertEqual(res["content"], "hello world")
        self.assertFalse(res["aborted"])

        # Stop event aborts cleanly
        stop_ev = threading.Event()
        stop_ev.set()
        mock_resp2 = MagicMock(status_code=200)
        mock_resp2.iter_lines.return_value = lines
        with patch.object(client._session, "post", return_value=mock_resp2):
            res2 = client.chat("qwen3:8b", [{"role": "user", "content": "hi"}], stop_event=stop_ev)
        self.assertTrue(res2["aborted"])

    def test_disable_mmap_runtime_option_injection(self) -> None:
        client = OllamaClient("http://localhost:11434")

        def _cfg_getter(disable_val: bool):
            return lambda key: disable_val if key == "disable_mmap" else config._DEFAULTS.get(key)

        # _merge_runtime_options directly
        with patch("ollama_gui.services.ollama_client.config.get", side_effect=_cfg_getter(True)):
            self.assertEqual(client._merge_runtime_options(), {"use_mmap": False})
            self.assertEqual(
                client._merge_runtime_options({"num_ctx": 8192}),
                {"num_ctx": 8192, "use_mmap": False},
            )
            self.assertEqual(
                client._merge_runtime_options({"use_mmap": True, "temperature": 0.2}),
                {"use_mmap": True, "temperature": 0.2},
            )

        with patch("ollama_gui.services.ollama_client.config.get", side_effect=_cfg_getter(False)):
            self.assertEqual(client._merge_runtime_options(), {})
            self.assertEqual(client._merge_runtime_options({"num_ctx": 8192}), {"num_ctx": 8192})

        # load_model / chat / generate / stop_model integration
        mock_load_resp = MagicMock(status_code=200)
        mock_load_resp.json.return_value = {"done": True}
        mock_stream_resp = MagicMock(status_code=200)
        mock_stream_resp.iter_lines.return_value = [
            json.dumps({"message": {"content": "ok"}, "response": "ok", "done": True}).encode("utf-8")
        ]

        with patch("ollama_gui.services.ollama_client.config.get", side_effect=_cfg_getter(True)):
            with patch.object(client._session, "post", return_value=mock_load_resp) as mock_post:
                client.load_model("qwen3:8b", num_ctx=32768)
                self.assertEqual(
                    mock_post.call_args.kwargs["json"]["options"],
                    {"use_mmap": False, "num_ctx": 32768},
                )

                mock_post.reset_mock()
                client.load_model("qwen3:8b", num_ctx=32768, options={"use_mmap": True})
                self.assertEqual(
                    mock_post.call_args.kwargs["json"]["options"],
                    {"use_mmap": True, "num_ctx": 32768},
                )

                mock_post.reset_mock()
                client.stop_model("qwen3:8b")
                self.assertNotIn("options", mock_post.call_args.kwargs["json"])

            with patch.object(client._session, "post", return_value=mock_stream_resp) as mock_post:
                client.chat("qwen3:8b", [{"role": "user", "content": "hi"}])
                self.assertEqual(mock_post.call_args.kwargs["json"]["options"], {"use_mmap": False})

                mock_post.reset_mock()
                client.chat("qwen3:8b", [{"role": "user", "content": "hi"}], options={"use_mmap": True})
                self.assertEqual(mock_post.call_args.kwargs["json"]["options"], {"use_mmap": True})

                mock_post.reset_mock()
                client.generate("qwen3:8b", "hi")
                self.assertEqual(mock_post.call_args.kwargs["json"]["options"], {"use_mmap": False})

        with patch("ollama_gui.services.ollama_client.config.get", side_effect=_cfg_getter(False)):
            with patch.object(client._session, "post", return_value=mock_load_resp) as mock_post:
                client.load_model("qwen3:8b", num_ctx=8192)
                self.assertEqual(mock_post.call_args.kwargs["json"]["options"], {"num_ctx": 8192})

            with patch.object(client._session, "post", return_value=mock_stream_resp) as mock_post:
                client.chat("qwen3:8b", [{"role": "user", "content": "hi"}])
                self.assertNotIn("options", mock_post.call_args.kwargs["json"])

                mock_post.reset_mock()
                client.generate("qwen3:8b", "hi")
                self.assertNotIn("options", mock_post.call_args.kwargs["json"])

    def test_upload_blob_skips_if_exists(self) -> None:
        client = OllamaClient("http://localhost:11434")
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"gguf-bytes")
            path = tf.name
        try:
            with (
                patch.object(client._session, "head", return_value=MagicMock(status_code=200)) as mock_head,
                patch.object(client._session, "post") as mock_post,
            ):
                digest = client.upload_blob(path)
                self.assertTrue(digest.startswith("sha256:"))
                mock_head.assert_called_once()
                mock_post.assert_not_called()
        finally:
            Path(path).unlink(missing_ok=True)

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
        with (
            patch("ollama_gui.utils.config.record_models_used") as mock_rec,
            patch("ollama_gui.utils.config.get_favorites", return_value=["mock:latest"]),
            patch(
                "ollama_gui.utils.config.get_all_last_used",
                return_value={"mock:latest": "2026-12-13T10:00:00+00:00"},
            ),
        ):
            models = manager.refresh_models()

        mock_rec.assert_called_once_with(["mock:latest"], min_interval_seconds=60)
        self.assertEqual(len(models), 1)
        model = models[0]
        self.assertEqual(model.name, "mock:latest")
        self.assertTrue(model.is_running)
        self.assertTrue(model.is_favorite)
        self.assertEqual(model.last_used_at, "2026-12-13T10:00:00+00:00")
        self.assertEqual(model.active_context_length, 65536)
        self.assertEqual(model.max_context_length, 131072)
        self.assertEqual(model.parameter_size, "8B")
        self.assertEqual(model.processor, "100% GPU")
        self.assertEqual(model.ram_size, 0)
        self.assertIn("tools", model.capabilities)

    @patch("ollama_gui.services.ollama_client.OllamaClient")
    def test_refresh_models_ram_spill(self, mock_client_cls: MagicMock) -> None:
        mock_client = mock_client_cls.return_value
        mock_client.list_models.return_value = [
            {"name": "gpu-only:q4", "size": 8_000_000_000, "digest": "a", "modified_at": ""},
            {"name": "partial-spill:q4", "size": 24_000_000_000, "digest": "b", "modified_at": ""},
            {"name": "cpu-only:q4", "size": 12_000_000_000, "digest": "c", "modified_at": ""},
            {"name": "idle-model:q4", "size": 4_000_000_000, "digest": "d", "modified_at": ""},
        ]
        mock_client.list_running.return_value = [
            {"name": "gpu-only:q4", "size": 8_000_000_000, "size_vram": 8_000_000_000},
            {"name": "partial-spill:q4", "size": 24_000_000_000, "size_vram": 19_200_000_000},
            {"name": "cpu-only:q4", "size": 12_000_000_000, "size_vram": 0},
        ]

        manager = ModelManager(client=mock_client)
        with (
            patch("ollama_gui.utils.config.record_models_used"),
            patch("ollama_gui.utils.config.get_favorites", return_value=[]),
            patch("ollama_gui.utils.config.get_all_last_used", return_value={}),
            patch("ollama_gui.utils.config.get_all_nicknames", return_value={}),
        ):
            models = {m.name: m for m in manager.refresh_models()}

        self.assertEqual(models["gpu-only:q4"].ram_size, 0)
        self.assertEqual(models["partial-spill:q4"].ram_size, 4_800_000_000)
        self.assertEqual(models["partial-spill:q4"].processor, "80% GPU / 20% CPU")
        self.assertEqual(models["cpu-only:q4"].vram_size, 0)
        self.assertEqual(models["cpu-only:q4"].ram_size, 12_000_000_000)
        self.assertEqual(models["cpu-only:q4"].processor, "100% CPU")
        self.assertIsNone(models["idle-model:q4"].ram_size)

    def test_format_active_model_memory(self) -> None:
        from ollama_gui.app import format_active_model_memory

        gb = 1024**3
        self.assertEqual(format_active_model_memory(8 * gb, 0), "8.0 GB VRAM")
        self.assertEqual(format_active_model_memory(8 * gb, None), "8.0 GB VRAM")
        self.assertEqual(format_active_model_memory(16 * gb, 4 * gb), "16.0 GB VRAM + 4.0 GB RAM")
        self.assertEqual(format_active_model_memory(0, 12 * gb), "12.0 GB RAM")
        self.assertEqual(format_active_model_memory(None, 12 * gb), "12.0 GB RAM")
        self.assertEqual(format_active_model_memory(0, 0), "")
        self.assertEqual(format_active_model_memory(None, None), "")

    def test_models_view_sorting_favorites_and_last_used(self) -> None:
        from ollama_gui.views.models_view import ModelsView

        dummy = MagicMock()
        m_never = LocalModel("alpha:q4", 100, "100 B", "a", "2026-10-01T00:00:00Z", is_favorite=False, last_used_at="")
        m_old = LocalModel(
            "bravo:q4",
            100,
            "100 B",
            "b",
            "2026-10-01T00:00:00Z",
            is_favorite=True,
            last_used_at="2026-12-01T12:00:00+00:00",
        )
        m_recent = LocalModel(
            "charlie:q4",
            100,
            "100 B",
            "c",
            "2026-10-01T00:00:00Z",
            is_running=True,
            is_favorite=False,
            last_used_at="2026-12-13T12:00:00+00:00",
        )
        items = [m_never, m_old, m_recent]

        dummy._sort_var.get.return_value = "Favorites First"
        self.assertEqual([m.name for m in ModelsView._sort_models(dummy, items)], ["bravo:q4", "charlie:q4", "alpha:q4"])

        dummy._sort_var.get.return_value = "Last Used (Recent)"
        self.assertEqual([m.name for m in ModelsView._sort_models(dummy, items)], ["charlie:q4", "bravo:q4", "alpha:q4"])

        dummy._sort_var.get.return_value = "Least Used (Stale)"
        self.assertEqual([m.name for m in ModelsView._sort_models(dummy, items)], ["alpha:q4", "bravo:q4", "charlie:q4"])

        dummy._sort_var.get.return_value = "Running First"
        self.assertEqual([m.name for m in ModelsView._sort_models(dummy, items)], ["charlie:q4", "bravo:q4", "alpha:q4"])

    def test_get_model_details_and_effort_baking(self) -> None:
        mock_client = MagicMock()
        mock_client.show_model.return_value = {
            "details": {"family": "gpt-oss", "parameter_size": "20B", "quantization_level": "MXFP4"},
            "parameters": "temperature 0.8\nnum_ctx 8192",
            "capabilities": ["completion", "thinking"],
            "template": "System: {{ .System }}\nReasoning: medium\n",
            "system": "Base prompt",
        }
        manager = ModelManager(client=mock_client)
        details = manager.get_model_details("gpt-oss:20b")
        self.assertEqual(details.parameters["num_ctx"], 8192)
        self.assertEqual(details.thinking_levels, ["off", "low", "medium", "high"])

        new_sys, new_tpl = prepare_effort_overrides(details, "high", None, None)
        self.assertIn("Reasoning: high", new_tpl or "")

        qwen_details = ModelDetails(name="qwen3:8b", family="qwen3", parameter_size="8B", quantization="Q4_K_M")
        q_sys, _ = prepare_effort_overrides(qwen_details, "off", "You are helpful.", None)
        self.assertTrue((q_sys or "").startswith("/no_think"))

    def test_get_model_details_verbose_only_for_cpu_embeddings(self) -> None:
        mock_client = MagicMock()
        mock_client.show_model.return_value = {
            "details": {"family": "qwen3", "parameter_size": "8B", "quantization_level": "Q4_K_M"},
            "model_info": {"qwen3.block_count": 36},
        }
        manager = ModelManager(client=mock_client)
        details = manager.get_model_details("qwen3:8b")
        self.assertEqual(details.cpu_resident_bytes, 0)
        mock_client.show_model.assert_called_once_with("qwen3:8b")

        mock_client.reset_mock()
        mock_client.show_model.side_effect = [
            {
                "details": {"family": "qwen4exp", "parameter_size": "56.4B", "quantization_level": "IQ3_XXS"},
                "model_info": {"qwen4exp.embedding_length_per_layer_input": 128, "qwen4exp.block_count": 41},
            },
            {
                "tensors": [
                    {"name": "per_layer_token_embd.weight", "type": "BF16", "shape": [128, 160003584]},
                ]
            },
        ]
        ple_details = manager.get_model_details("qwen4-35b-a3b-ista:iq3_xxs")
        self.assertEqual(ple_details.cpu_resident_bytes, 40_960_917_504)
        self.assertEqual(mock_client.show_model.call_count, 2)
        self.assertEqual(mock_client.show_model.call_args_list[0].args, ("qwen4-35b-a3b-ista:iq3_xxs",))
        self.assertEqual(mock_client.show_model.call_args_list[1].kwargs, {"verbose": True})


class TestHeadlessGUISmoke(unittest.TestCase):
    """Headless lifecycle smoke test across all views and modals."""

    def test_app_views_and_dialogs(self) -> None:
        if tk is None:
            self.skipTest("tkinter unavailable in this Python environment")
        from ollama_gui.app import OllamaGUI
        from ollama_gui.views.components.clone_dialog import CloneDialog
        from ollama_gui.views.components.create_model_dialog import CreateModelDialog
        from ollama_gui.views.components.launch_dialog import LaunchDialog
        from ollama_gui.views.components.profile_dialog import ProfileDialog
        from ollama_gui.views.components.tooltip import ToolTip
        from ollama_gui.views.components.vscode_dialog import VSCodeDialog

        sample_model = LocalModel(
            name="qwen3:8b",
            size=5_000_000_000,
            size_display="4.7 GB",
            digest="abc123",
            modified_at="2026-10-01T00:00:00Z",
            parameter_size="8B",
            quantization="Q4_K_M",
            family="qwen3",
            max_context_length=32768,
            capabilities=["completion", "thinking"],
        )

        orig_cfg_dir = config._CONFIG_DIR
        orig_cfg_file = config._CONFIG_FILE
        orig_cfg_cache = config._config
        with (
            tempfile.TemporaryDirectory() as tmp_bs_dir,
            patch("ollama_gui.app.StatusMonitor.start", return_value=None),
            patch("ollama_gui.app.StatusMonitor.force_refresh", return_value=None),
            patch("ollama_gui.utils.hotkeys.GlobalHotkeyManager.start", return_value=(False, "Disabled")),
            patch("ollama_gui.services.voice_engine.VoiceEngine.start_hands_free", return_value=None),
            patch("ollama_gui.views.brainstorm_view.discover_default_workspace_roots", return_value=[]),
            patch("ollama_gui.services.brainstorm_store.BRAINSTORM_THREADS_FILE", Path(tmp_bs_dir) / "threads.json"),
            patch("ollama_gui.services.model_manager.ModelManager.refresh_models", return_value=[sample_model]),
            patch(
                "ollama_gui.services.model_manager.ModelManager.get_model_details",
                return_value=ModelDetails(
                    name="qwen3:8b",
                    family="qwen3",
                    parameter_size="8B",
                    quantization="Q4_K_M",
                    context_length=32768,
                    thinking_levels=["off", "on"],
                ),
            ),
        ):
            config._CONFIG_DIR = Path(tmp_bs_dir)
            config._CONFIG_FILE = Path(tmp_bs_dir) / "config.json"
            config._config = None
            try:
                app = OllamaGUI()
            except tk.TclError as exc:
                config._CONFIG_DIR = orig_cfg_dir
                config._CONFIG_FILE = orig_cfg_file
                config._config = orig_cfg_cache
                self.skipTest(f"Tk display unavailable: {exc}")
            try:
                left, top, right, bottom = theme.get_monitor_work_area(app, 0, 0)
                self.assertGreater(right, left)
                self.assertGreater(bottom, top)

                # Verify tooltip stays on simulated secondary monitors (right & left)
                tip = ToolTip(app, "Sample tooltip")
                with (
                    patch.object(app, "winfo_rootx", return_value=2400),
                    patch.object(app, "winfo_rooty", return_value=200),
                    patch.object(app, "winfo_width", return_value=20),
                    patch.object(app, "winfo_height", return_value=20),
                    patch("ollama_gui.utils.theme.get_monitor_work_area", return_value=(1920, 0, 3840, 1040)),
                ):
                    tip._show()
                    app.update()
                    self.assertGreaterEqual(tip.tip_window.winfo_x(), 1920)
                    tip._hide()

                with (
                    patch.object(app, "winfo_rootx", return_value=-900),
                    patch.object(app, "winfo_rooty", return_value=200),
                    patch.object(app, "winfo_width", return_value=20),
                    patch.object(app, "winfo_height", return_value=20),
                    patch("ollama_gui.utils.theme.get_monitor_work_area", return_value=(-1920, 0, 0, 1040)),
                ):
                    tip._show()
                    app.update()
                    self.assertLess(tip.tip_window.winfo_x(), 0)
                    tip._hide()

                for view_name in ("Dashboard", "Models", "Running", "Chat", "Brainstorm", "Benchmark", "Remote", "Settings"):
                    app.navigate(view_name)
                    app.update()
                bs_view = app._views["Brainstorm"]
                bs_view._set_nav_tab("Files")
                app.update()
                bs_view._toggle_nav_panel()
                app.update()
                bs_view._toggle_nav_panel()
                bs_view._set_nav_tab("Projects")
                app.update()
                app.show_model_detail("qwen3:8b")
                app.update()

                for dlg in (
                    LaunchDialog(app, "qwen3:8b", app.model_manager, max_context=32768, model_size=sample_model.size, parameter_size="8B"),
                    CreateModelDialog(app, app.model_manager, [sample_model], base_model="qwen3:8b"),
                    VSCodeDialog(app, "qwen3:8b", all_models=[sample_model]),
                    ProfileDialog(app, app.model_manager, [sample_model]),
                    CloneDialog(app, "qwen3:8b", app.model_manager),
                ):
                    dlg.update()
                    dlg.destroy()
            finally:
                app._on_close()
                config._CONFIG_DIR = orig_cfg_dir
                config._CONFIG_FILE = orig_cfg_file
                config._config = orig_cfg_cache


class TestAPIProxy(unittest.TestCase):
    """Tests for the built-in authenticated API Gateway reverse proxy."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_dir = config._CONFIG_DIR
        self._orig_file = config._CONFIG_FILE
        config._CONFIG_DIR = Path(self._tmp.name)
        config._CONFIG_FILE = config._CONFIG_DIR / "config.json"
        config._config = None

    def tearDown(self) -> None:
        config._CONFIG_DIR = self._orig_dir
        config._CONFIG_FILE = self._orig_file
        config._config = None
        self._tmp.cleanup()

    def test_proxy_api_key_generation_and_local_ips(self) -> None:
        from ollama_gui.services.api_proxy import get_local_ip_addresses

        k1 = config.get_or_create_proxy_api_key()
        self.assertTrue(k1.startswith("ogui_"))
        self.assertEqual(config.get_or_create_proxy_api_key(), k1)

        ips = get_local_ip_addresses()
        self.assertGreaterEqual(len(ips), 1)
        self.assertTrue(any(ip == "127.0.0.1" for _, ip in ips))

    def test_proxy_auth_forwarding_and_streaming(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import requests
        from ollama_gui.services.api_proxy import APIProxyServer

        seen_headers: list[dict[str, str]] = []

        class _MockUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                seen_headers.append({k.lower(): v for k, v in self.headers.items()})
                payload = json.dumps({"path": self.path, "ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                self.wfile.write(b'{"chunk":1}\n')
                self.wfile.flush()
                self.wfile.write(b'{"chunk":2,"done":true}\n')
                self.wfile.flush()

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
        u_port = upstream.server_address[1]
        u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        u_thread.start()

        logs = []
        proxy = APIProxyServer(
            target_url_getter=lambda: f"http://127.0.0.1:{u_port}",
            on_log=logs.append,
        )
        try:
            proxy.start("127.0.0.1", 0, require_auth=True, api_key="ogui_secret_test")
            base = f"http://127.0.0.1:{proxy.port}"

            # 1. Missing / invalid key -> 401
            r_unauth = requests.get(f"{base}/api/tags", timeout=5)
            self.assertEqual(r_unauth.status_code, 401)
            r_wrong = requests.get(f"{base}/api/tags", headers={"Authorization": "Bearer wrong"}, timeout=5)
            self.assertEqual(r_wrong.status_code, 401)

            # 2. Valid Bearer token -> 200 and auth header stripped before upstream
            r_ok = requests.get(f"{base}/api/tags", headers={"Authorization": "Bearer ogui_secret_test"}, timeout=5)
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json(), {"path": "/api/tags", "ok": True})
            self.assertNotIn("authorization", seen_headers[-1])

            # 3. Valid X-API-Key + streaming POST
            r_stream = requests.post(
                f"{base}/api/chat",
                headers={"X-API-Key": "ogui_secret_test"},
                json={"model": "test"},
                stream=True,
                timeout=5,
            )
            self.assertEqual(r_stream.status_code, 200)
            lines = [line.decode("utf-8") for line in r_stream.iter_lines() if line]
            self.assertEqual(len(lines), 2)

            # 4. CORS preflight
            r_opt = requests.options(f"{base}/v1/chat/completions", timeout=5)
            self.assertEqual(r_opt.status_code, 204)

            # 5. Live auth toggle off
            proxy.update_auth(False, "ogui_secret_test")
            r_open = requests.get(f"{base}/api/version", timeout=5)
            self.assertEqual(r_open.status_code, 200)
            self.assertGreaterEqual(len(logs), 5)
        finally:
            proxy.stop()
            upstream.shutdown()
            upstream.server_close()


class TestBrainstormVoice(unittest.TestCase):
    """Tests for SentenceSplitter, project context loader, and hotkey parser."""

    def test_sentence_splitter_markdown_and_code_fences(self) -> None:
        from ollama_gui.services.voice_engine import SentenceSplitter

        sp = SentenceSplitter()
        out: list[str] = []
        chunks = [
            "Check **app.py** and pi = 3.",
            "14 in [docs](https://example.com). Here is `code`:\n``",
            "`python\nprint('should skip')\n`",
            "``\nDone! Next step",
        ]
        for ch in chunks:
            out.extend(sp.feed(ch))
        out.extend(sp.flush())

        joined = " | ".join(out)
        self.assertIn("Check app.py and pi = 3.14 in docs.", out[0])
        self.assertNotIn("should skip", joined)
        self.assertNotIn("print", joined)
        self.assertNotIn("**", joined)
        self.assertNotIn("https://", joined)
        self.assertTrue(any("Done!" in s for s in out))
        self.assertEqual(out[-1], "Next step")

    def test_load_project_context(self) -> None:
        from ollama_gui.services.voice_engine import load_project_context

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "README.md").write_text("# Demo\nHello project.", encoding="utf-8")
            (root / "AGENTS.md").write_text("Use pytest.", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("ignored", encoding="utf-8")
            (root / "venv").mkdir()
            (root / "venv" / "secret.py").write_text("ignored", encoding="utf-8")
            extra = root / "extra.txt"
            extra.write_text("Extra detail.", encoding="utf-8")

            md, labels = load_project_context(str(root), extra_files=[str(extra)], max_chars=2000)
            self.assertIn("README.md", labels)
            self.assertIn("AGENTS.md", labels)
            self.assertIn("extra.txt", labels)
            self.assertNotIn(".git", md)
            self.assertNotIn("venv", md)
            self.assertIn("Hello project.", md)

            md_small, _ = load_project_context(str(root), max_chars=300)
            self.assertLessEqual(len(md_small), 350)

    def test_parse_hotkey(self) -> None:
        from ollama_gui.utils.hotkeys import MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, parse_hotkey

        parsed = parse_hotkey("Ctrl+Alt+Space")
        self.assertEqual(parsed, (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 0x20))
        self.assertEqual(parse_hotkey("Alt+F9"), (MOD_ALT | MOD_NOREPEAT, 0x78))
        self.assertIsNone(parse_hotkey("Disabled"))
        self.assertIsNone(parse_hotkey("Space"))
        self.assertIsNone(parse_hotkey("Ctrl+UnknownKey"))

    def test_brainstorm_projects_files_and_store(self) -> None:
        from ollama_gui.services.brainstorm_store import (
            BrainstormStore,
            build_context_from_project,
            detect_git_branch,
            detect_project_icon,
            list_project_files,
            list_projects,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_godot = root / "my_game"
            p_godot.mkdir()
            (p_godot / "project.godot").write_text("[application]", encoding="utf-8")
            (p_godot / ".git").mkdir()
            (p_godot / ".git" / "HEAD").write_text("ref: refs/heads/feature/voice\n", encoding="utf-8")
            (p_godot / "README.md").write_text("# My Game\nAction RPG.", encoding="utf-8")
            (p_godot / "main.gd").write_text("extends Node\n", encoding="utf-8")
            (p_godot / "icon.png").write_bytes(b"\x89PNG")
            (p_godot / "venv").mkdir()
            (p_godot / "venv" / "skip.py").write_text("x=1", encoding="utf-8")

            p_py = root / "alpha_py"
            p_py.mkdir()
            (p_py / "pyproject.toml").write_text("[project]\nname='a'", encoding="utf-8")

            self.assertEqual(detect_project_icon(p_godot), "🎮")
            self.assertEqual(detect_project_icon(p_py), "🐍")
            self.assertEqual(detect_git_branch(p_godot), "feature/voice")
            self.assertEqual(detect_git_branch(p_py), "")

            projs = list_projects([str(root)], pinned_projects=[str(p_godot)])
            self.assertEqual(len(projs), 2)
            self.assertEqual(projs[0].name, "my_game")  # pinned first
            self.assertTrue(projs[0].pinned)
            self.assertEqual(projs[1].name, "alpha_py")

            files = list_project_files(str(p_godot))
            self.assertIn("README.md", files)
            self.assertIn("main.gd", files)
            self.assertIn("icon.png", files)
            self.assertNotIn("venv/skip.py", files)

            ctx_md, labels = build_context_from_project(str(p_godot), ["README.md", "main.gd"], max_chars=2000)
            self.assertIn("README.md", labels)
            self.assertIn("main.gd", labels)
            self.assertIn("Action RPG.", ctx_md)

            store_file = root / "threads.json"
            store = BrainstormStore(store_file=store_file)
            t1 = store.create_thread(project_path=str(p_godot), model="gemma4")
            t2 = store.create_thread(project_path=str(p_godot), model="gemma4")
            self.assertEqual(t1.title, "New Brainstorm")
            store.update_thread(t1.id, messages=[{"role": "user", "content": "How should I design the inventory UI?"}])
            self.assertTrue(store.get_thread(t1.id).title.startswith("How should I design"))

            store.toggle_pin_thread(t2.id)
            ordered = store.list_threads(project_path=str(p_godot))
            self.assertEqual(ordered[0].id, t2.id)  # pinned first

            searched = store.list_threads(project_path=str(p_godot), query="inventory")
            self.assertEqual([t.id for t in searched], [t1.id])

            # Reload from disk
            store2 = BrainstormStore(store_file=store_file)
            self.assertEqual(len(store2.list_threads(project_path=str(p_godot))), 2)
            store2.delete_thread(t2.id)
            self.assertEqual(len(store2.list_threads(project_path=str(p_godot))), 1)

    def test_brainstorm_chat_streaming_callback_arity(self) -> None:
        from ollama_gui.views.brainstorm_view import BrainstormView

        client = OllamaClient("http://localhost:11434")
        seen_arities: list[int] = []
        lines = [
            json.dumps({"message": {"content": "Hello "}, "done": False}).encode("utf-8"),
            json.dumps({"message": {"content": "there!"}, "done": True, "eval_count": 2, "eval_duration": 1000}).encode("utf-8"),
        ]
        mock_resp = MagicMock(status_code=200)
        mock_resp.iter_lines.return_value = lines

        def _cb(*args):
            seen_arities.append(len(args))

        with patch.object(client._session, "post", return_value=mock_resp):
            client.chat("gemma4", [{"role": "user", "content": "hi"}], callback=_cb)
        self.assertEqual(seen_arities, [4, 4])

        # Exercise BrainstormView._start_turn against a real OllamaClient.chat callback signature
        dummy = MagicMock()
        dummy._display_to_model = {"Gemma 4": "gemma4"}
        dummy._model_var.get.return_value = "Gemma 4"
        dummy._active_thread = MagicMock(id="t1", messages=[])
        dummy._stop_event = threading.Event()
        dummy._splitter = MagicMock()
        dummy._splitter.feed.return_value = []
        dummy._splitter.flush.return_value = []
        dummy._first_token_at = None
        dummy._last_meta = None
        dummy._turn_id = 0
        dummy._speak_var.get.return_value = False
        dummy._deps_ok = True
        dummy._voice.is_kokoro_ready.return_value = False
        dummy._effort_var.get.return_value = "Off"
        dummy._resolve_think_param.return_value = False
        dummy._build_api_messages.return_value = [{"role": "user", "content": "hi"}]
        dummy._client = client
        dummy.winfo_exists.return_value = False

        mock_resp2 = MagicMock(status_code=200)
        mock_resp2.iter_lines.return_value = lines
        with (
            patch.object(client._session, "post", return_value=mock_resp2),
            patch("ollama_gui.utils.config.get_model_config", return_value={}),
            patch("ollama_gui.utils.config.record_model_used"),
            patch("ollama_gui.views.brainstorm_view.run_in_thread", side_effect=lambda fn, on_success=None, on_error=None: on_success(fn()) if on_success else fn()),
        ):
            BrainstormView._start_turn(dummy, "Can you hear me?")
        self.assertEqual(dummy._last_meta["eval_count"], 2)

    def test_adaptive_vad_and_empty_speech_session_done(self) -> None:
        from ollama_gui.services.voice_engine import AdaptiveVAD, VoiceEngine

        vad = AdaptiveVAD(initial_noise_floor=0.005)
        frame = 0.064
        # Learn noisy condenser mic ambient floor (~0.018)
        for _ in range(40):
            ev = vad.process_rms(0.018, frame, user_threshold=0.02, silence_limit=0.9)
            self.assertEqual(ev, "none")
        self.assertGreater(vad.noise_floor, 0.012)

        # User starts speaking loudly (~0.09)
        events = [vad.process_rms(0.09, frame, user_threshold=0.02, silence_limit=0.9) for _ in range(4)]
        self.assertIn("speech_start", events)
        self.assertTrue(vad.in_speech)

        # User stops speaking, returning to noisy 0.018 ambient floor -> must auto-end within ~1.0s
        end_events = [vad.process_rms(0.018, frame, user_threshold=0.02, silence_limit=0.9) for _ in range(18)]
        self.assertIn("speech_end", end_events)
        self.assertFalse(vad.in_speech)

        # Empty speech session (0 sentences) must still invoke on_session_done
        eng = VoiceEngine()
        done_ev = threading.Event()
        eng.begin_speech_session(on_session_done=done_ev.set)
        self.assertTrue(eng.is_speech_session_active)
        eng.finish_speech_session()
        self.assertTrue(done_ev.wait(timeout=2.0))
        self.assertFalse(eng.is_speech_session_active)

    def test_silero_stream_vad_state_machine(self) -> None:
        from ollama_gui.services.voice_engine import SileroStreamVAD

        vad = SileroStreamVAD(max_utterance_sec=2.0)
        dt = 0.032

        # Dead silence / below min_rms rejected even if prob is high
        for _ in range(10):
            self.assertEqual(vad.process_frame(0.95, 0.0005, dt, 0.45, 0.9), "none")
        self.assertFalse(vad.in_speech)

        # Single transient click rejected
        self.assertEqual(vad.process_frame(0.90, 0.02, dt, 0.45, 0.9), "none")
        self.assertEqual(vad.process_frame(0.05, 0.003, dt, 0.45, 0.9), "none")
        self.assertFalse(vad.in_speech)

        # Quiet speech (rms=0.004, prob=0.80) starts after >= 0.12s (4 frames * 0.032s = 0.128s)
        events = [vad.process_frame(0.80, 0.004, dt, 0.45, 0.9) for _ in range(4)]
        self.assertEqual(events[-1], "speech_start")
        self.assertTrue(vad.in_speech)

        # Hysteresis: prob=0.35 >= p_off (0.45*0.70=0.315) stays speaking without building silence
        for _ in range(5):
            self.assertEqual(vad.process_frame(0.35, 0.004, dt, 0.45, 0.9), "speaking")
        self.assertEqual(vad.silence_sec, 0.0)

        # Silence auto-ends within ~0.9s (30 frames * 0.032s = 0.96s)
        end_events = [vad.process_frame(0.05, 0.002, dt, 0.45, 0.9) for _ in range(30)]
        self.assertIn("speech_end", end_events)
        self.assertFalse(vad.in_speech)

        # Max utterance cap triggers speech_end even during continuous speech
        vad2 = SileroStreamVAD(max_utterance_sec=0.5)
        all_evs = [vad2.process_frame(0.90, 0.01, dt, 0.45, 0.9) for _ in range(25)]
        self.assertIn("speech_start", all_evs)
        self.assertIn("speech_end", all_evs)

    def test_normalize_audio_for_stt(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        from ollama_gui.services.voice_engine import normalize_audio_for_stt

        quiet = np.array([0.0, 0.04, -0.02, 0.01], dtype=np.float32)
        normed = normalize_audio_for_stt(quiet)
        self.assertAlmostEqual(float(np.max(np.abs(normed))), 0.5, places=4)

        silence = np.array([0.0, 0.0005, -0.0003], dtype=np.float32)
        np.testing.assert_allclose(normalize_audio_for_stt(silence), silence)

        loud = np.array([0.0, 0.6, -0.4], dtype=np.float32)
        np.testing.assert_allclose(normalize_audio_for_stt(loud), loud)

    def test_silero_onnx_live_if_available(self) -> None:
        try:
            import numpy as np
            from faster_whisper.vad import get_vad_model
        except Exception:
            self.skipTest("faster_whisper / onnxruntime / numpy not installed")
        from ollama_gui.services.voice_engine import SileroStreamVAD

        vad = SileroStreamVAD(session=get_vad_model().session)
        vad.reset_states()
        silence_chunk = np.zeros(512, dtype=np.float32)
        probs = [vad.score_chunk(silence_chunk)[0] for _ in range(10)]
        self.assertTrue(all(p < 0.25 for p in probs), f"Expected silence probs < 0.25, got {probs}")

    def test_silero_barge_in_and_turn_handling(self) -> None:
        from ollama_gui.services.voice_engine import SileroStreamVAD

        self.assertTrue(config._DEFAULTS.get("brainstorm_barge_in"))

        vad = SileroStreamVAD(max_utterance_sec=5.0)
        dt = 0.032

        # Low-probability echo/speaker audio rejected
        for _ in range(12):
            self.assertFalse(vad.check_barge_in(0.50, 0.01, dt, prob_threshold=0.45))
        self.assertFalse(vad.in_speech)

        # Single brief click/pop rejected
        self.assertFalse(vad.check_barge_in(0.95, 0.02, dt, prob_threshold=0.45))
        self.assertFalse(vad.check_barge_in(0.10, 0.003, dt, prob_threshold=0.45))
        self.assertEqual(vad.barge_sec, 0.0)
        self.assertFalse(vad.in_speech)

        # Below min_rms rejected even at high prob
        for _ in range(10):
            self.assertFalse(vad.check_barge_in(0.95, 0.001, dt, prob_threshold=0.45))
        self.assertFalse(vad.in_speech)

        # Sustained speech (prob=0.80 >= max(0.65, 0.45+0.15)=0.65, rms=0.004) triggers at >= 0.22s (7 frames = 0.224s)
        results = [vad.check_barge_in(0.80, 0.004, dt, prob_threshold=0.45) for _ in range(7)]
        self.assertFalse(any(results[:-1]))
        self.assertTrue(results[-1])
        self.assertTrue(vad.in_speech)

        # Subsequent process_frame calls seamlessly track speaking -> speech_end
        self.assertEqual(vad.process_frame(0.75, 0.005, dt, 0.45, 0.9), "speaking")
        end_events = [vad.process_frame(0.05, 0.001, dt, 0.45, 0.9) for _ in range(30)]
        self.assertIn("speech_end", end_events)
        self.assertFalse(vad.in_speech)


if __name__ == "__main__":
    unittest.main()
