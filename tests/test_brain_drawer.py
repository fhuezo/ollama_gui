"""Headless CustomTkinter tests for ArtifactDrawer Brain tab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import customtkinter as ctk
from PIL import Image

from ollama_gui.views.components.artifact_drawer import ArtifactDrawer


@dataclass
class _FakeBrainAsset:
    id: str
    kind: str
    name: str
    abs_path: str
    caption: str = ""
    width: int = 0
    height: int = 0
    size_bytes: int = 0
    created_at: str = ""
    source: str = ""


class TestBrainDrawer(unittest.TestCase):
    """Headless lifecycle, filtering, preview, and callback tests for the Brain tab."""

    def _make_root(self) -> ctk.CTk:
        root = ctk.CTk()
        root.withdraw()
        return root

    def test_backwards_compatible_init_without_brain_callbacks(self) -> None:
        root = self._make_root()
        try:
            drawer = ArtifactDrawer(root)
            root.update()

            self.assertIsNotNone(drawer._tab_brain)
            drawer.select_tab("Brain")
            self.assertEqual(drawer._tabs.get(), "Brain")
            self.assertIsNone(drawer._brain_preview_ctk_img)
            self.assertEqual(drawer._brain_asset_var.get(), "(no brain assets)")
            self.assertIn("No assets stored in .ollama_brain/", drawer._brain_image_lbl.cget("text"))
        finally:
            root.destroy()

    def test_set_brain_assets_accepts_dicts_and_objects_and_disambiguates(self) -> None:
        root = self._make_root()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                img_path = tmp / "helmet_ref.png"
                Image.new("RGB", (400, 300), "navy").save(img_path)

                file_path = tmp / "spec.md"
                file_path.write_text("# Spec\nHello Brain", encoding="utf-8")

                art1_path = tmp / "design_a.md"
                art1_path.write_text("Design A", encoding="utf-8")
                art2_path = tmp / "design_b.md"
                art2_path.write_text("Design B", encoding="utf-8")

                assets = [
                    {
                        "id": "img001",
                        "kind": "image",
                        "name": "helmet_ref.png",
                        "abs_path": str(img_path),
                        "caption": "Front view",
                        "width": 400,
                        "height": 300,
                        "size_bytes": img_path.stat().st_size,
                        "source": "upload",
                    },
                    _FakeBrainAsset(
                        id="file002",
                        kind="file",
                        name="spec.md",
                        abs_path=str(file_path),
                        size_bytes=file_path.stat().st_size,
                        source="chat",
                    ),
                    _FakeBrainAsset(
                        id="art111aaa",
                        kind="artifact",
                        name="Design Note",
                        abs_path=str(art1_path),
                        source="agent",
                    ),
                    {
                        "id": "art222bbb",
                        "kind": "artifact",
                        "name": "Design Note",
                        "abs_path": str(art2_path),
                        "source": "agent",
                    },
                ]

                drawer = ArtifactDrawer(root)
                drawer.set_brain_assets(assets)
                root.update()

                self.assertEqual(len(drawer._brain_assets), 4)
                self.assertEqual(len(drawer._brain_filtered), 4)
                menu_values = drawer._brain_menu.cget("values")
                self.assertEqual(
                    menu_values,
                    [
                        "🖼 helmet_ref.png",
                        "📄 spec.md",
                        "📝 Design Note (111aaa)",
                        "📝 Design Note (222bbb)",
                    ],
                )

                # Realistic timestamped IDs share the same prefix, so [-6:] disambiguates cleanly
                drawer.set_brain_assets(
                    [
                        {
                            "id": "img_20270101_120000_a1b2c3",
                            "kind": "image",
                            "name": "shot.png",
                            "abs_path": str(img_path),
                        },
                        {
                            "id": "img_20270101_120000_d4e5f6",
                            "kind": "image",
                            "name": "shot.png",
                            "abs_path": str(img_path),
                        },
                    ]
                )
                root.update()
                self.assertEqual(
                    drawer._brain_menu.cget("values"),
                    ["🖼 shot.png (a1b2c3)", "🖼 shot.png (d4e5f6)"],
                )
        finally:
            root.destroy()

    def test_filter_switching_updates_filtered_list_and_dropdown(self) -> None:
        root = self._make_root()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                img_path = tmp / "ref.png"
                Image.new("RGB", (64, 64), "teal").save(img_path)
                file_path = tmp / "notes.txt"
                file_path.write_text("file body", encoding="utf-8")
                art_path = tmp / "plan.md"
                art_path.write_text("artifact body", encoding="utf-8")

                drawer = ArtifactDrawer(root)
                drawer.set_brain_assets(
                    [
                        {"id": "1", "kind": "image", "name": "ref.png", "abs_path": str(img_path)},
                        {"id": "2", "kind": "file", "name": "notes.txt", "abs_path": str(file_path)},
                        {"id": "3", "kind": "artifact", "name": "plan.md", "abs_path": str(art_path)},
                    ]
                )
                root.update()

                drawer._on_brain_filter_changed("Images")
                root.update()
                self.assertEqual([a["id"] for a in drawer._brain_filtered], ["1"])
                self.assertEqual(drawer._brain_menu.cget("values"), ["🖼 ref.png"])
                self.assertEqual(drawer._brain_asset_var.get(), "🖼 ref.png")

                drawer._on_brain_filter_changed("Files")
                root.update()
                self.assertEqual([a["id"] for a in drawer._brain_filtered], ["2"])
                self.assertEqual(drawer._brain_menu.cget("values"), ["📄 notes.txt"])
                self.assertEqual(drawer._brain_asset_var.get(), "📄 notes.txt")

                drawer._on_brain_filter_changed("Artifacts")
                root.update()
                self.assertEqual([a["id"] for a in drawer._brain_filtered], ["3"])
                self.assertEqual(drawer._brain_menu.cget("values"), ["📝 plan.md"])
                self.assertEqual(drawer._brain_asset_var.get(), "📝 plan.md")

                drawer._on_brain_filter_changed("All")
                root.update()
                self.assertEqual(len(drawer._brain_filtered), 3)
        finally:
            root.destroy()

    def test_image_thumbnail_and_missing_image_fallback(self) -> None:
        root = self._make_root()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                large_img = tmp / "wide.png"
                Image.new("RGB", (520, 440), "orange").save(large_img)
                missing_img = tmp / "missing.png"

                drawer = ArtifactDrawer(root)
                drawer.set_brain_assets(
                    [
                        {
                            "id": "img_ok",
                            "kind": "image",
                            "name": "wide.png",
                            "abs_path": str(large_img),
                            "width": 520,
                            "height": 440,
                            "size_bytes": large_img.stat().st_size,
                            "caption": "Wide concept",
                            "source": "upload",
                        },
                        {
                            "id": "img_missing",
                            "kind": "image",
                            "name": "missing.png",
                            "abs_path": str(missing_img),
                        },
                    ]
                )
                root.update()

                self.assertIsInstance(drawer._brain_preview_ctk_img, ctk.CTkImage)
                w, h = drawer._brain_preview_ctk_img.cget("size")
                self.assertLessEqual(w, 260)
                self.assertLessEqual(h, 220)
                self.assertEqual(drawer._brain_image_lbl.cget("text"), "")
                self.assertIn("520×440", drawer._brain_meta_lbl.cget("text"))
                self.assertIn("Wide concept", drawer._brain_meta_lbl.cget("text"))

                # Select missing image -> graceful fallback and cleared CTkImage
                drawer._brain_asset_var.set("🖼 missing.png")
                drawer._on_brain_asset_selected("🖼 missing.png")
                root.update()
                self.assertIsNone(drawer._brain_preview_ctk_img)
                self.assertIn("not found", drawer._brain_image_lbl.cget("text").lower())
        finally:
            root.destroy()

    def test_text_and_artifact_preview_read_only_and_truncated(self) -> None:
        root = self._make_root()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                long_file = tmp / "long.md"
                long_content = "A" * 6500
                long_file.write_text(long_content, encoding="utf-8")

                bad_utf8 = tmp / "mixed.txt"
                bad_utf8.write_bytes(b"hello \xff\xfe world")

                drawer = ArtifactDrawer(root)
                drawer.set_brain_assets(
                    [
                        {
                            "id": "art_long",
                            "kind": "artifact",
                            "name": "long.md",
                            "abs_path": str(long_file),
                            "size_bytes": long_file.stat().st_size,
                        },
                        {
                            "id": "file_utf8",
                            "kind": "file",
                            "name": "mixed.txt",
                            "abs_path": str(bad_utf8),
                        },
                    ]
                )
                root.update()

                self.assertIsNone(drawer._brain_preview_ctk_img)
                self.assertEqual(drawer._brain_text_box.cget("state"), "disabled")
                rendered = drawer._brain_text_box.get("1.0", "end-1c")
                self.assertEqual(len(rendered), 6000)
                self.assertEqual(rendered, long_content[:6000])

                drawer._brain_asset_var.set("📄 mixed.txt")
                drawer._on_brain_asset_selected("📄 mixed.txt")
                root.update()
                rendered_mixed = drawer._brain_text_box.get("1.0", "end-1c")
                self.assertIn("hello", rendered_mixed)
                self.assertIn("world", rendered_mixed)
                self.assertIn("\ufffd", rendered_mixed)
        finally:
            root.destroy()

    def test_callbacks_copy_path_and_empty_state_reset(self) -> None:
        root = self._make_root()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                img_path = tmp / "thumb.png"
                Image.new("RGBA", (100, 100), "purple").save(img_path)

                folder_calls: list[bool] = []
                deleted_ids: list[str] = []

                drawer = ArtifactDrawer(
                    root,
                    on_open_brain_folder=lambda: folder_calls.append(True),
                    on_delete_brain_asset=deleted_ids.append,
                )
                drawer.set_brain_assets(
                    [
                        {
                            "id": "asset-xyz",
                            "kind": "image",
                            "name": "thumb.png",
                            "abs_path": str(img_path),
                        }
                    ]
                )
                root.update()
                self.assertIsNotNone(drawer._brain_preview_ctk_img)

                # Copy path -> clipboard + "Copied!" feedback
                drawer._brain_copy_btn.invoke()
                root.update()
                self.assertEqual(drawer.clipboard_get(), str(img_path))
                self.assertEqual(drawer._brain_status_lbl.cget("text"), "Copied!")

                # Open folder callback
                drawer._brain_folder_btn.invoke()
                self.assertEqual(folder_calls, [True])

                # Delete callback
                drawer._brain_remove_btn.invoke()
                self.assertEqual(deleted_ids, ["asset-xyz"])

                # Theme update doesn't fail
                drawer.apply_theme_tags()

                # Empty state resets preview and clears _brain_preview_ctk_img
                drawer.set_brain_assets([])
                root.update()
                self.assertIsNone(drawer._brain_preview_ctk_img)
                self.assertEqual(drawer._brain_asset_var.get(), "(no brain assets)")
                self.assertEqual(drawer._brain_copy_btn.cget("state"), "disabled")
                self.assertEqual(drawer._brain_remove_btn.cget("state"), "disabled")
                self.assertIn("No assets stored in .ollama_brain/", drawer._brain_image_lbl.cget("text"))
        finally:
            root.destroy()

    def test_destroy_cancels_pending_after_callback_and_clears_image_ref(self) -> None:
        root = self._make_root()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                img_path = tmp / "thumb.png"
                Image.new("RGB", (60, 60), "blue").save(img_path)

                drawer = ArtifactDrawer(root)
                drawer.set_brain_assets(
                    [{"id": "img_1", "kind": "image", "name": "thumb.png", "abs_path": str(img_path)}]
                )
                root.update()
                drawer._copy_brain_path()
                self.assertIsNotNone(drawer._brain_copy_after_id)
                self.assertIsNotNone(drawer._brain_preview_ctk_img)

                with patch.object(drawer, "after_cancel", wraps=drawer.after_cancel) as mock_cancel:
                    drawer.destroy()
                    mock_cancel.assert_called_once()
                self.assertIsNone(drawer._brain_copy_after_id)
                self.assertIsNone(drawer._brain_preview_ctk_img)
        finally:
            root.destroy()

    def test_oversized_image_rejected_gracefully_in_preview(self) -> None:
        root = self._make_root()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                img_path = tmp / "huge.png"
                Image.new("RGB", (32, 32), "red").save(img_path)

                drawer = ArtifactDrawer(root)

                # 1. File size > 25 MB
                fake_stat = MagicMock()
                fake_stat.st_mode = stat.S_IFREG | 0o644
                fake_stat.st_size = 26 * 1024 * 1024
                with patch.object(Path, "stat", return_value=fake_stat):
                    drawer.set_brain_assets(
                        [{"id": "img_big_bytes", "kind": "image", "name": "huge.png", "abs_path": str(img_path)}]
                    )
                    root.update()
                self.assertIsNone(drawer._brain_preview_ctk_img)
                self.assertIn("25 MB", drawer._brain_image_lbl.cget("text"))

                # 2. Pixel dimensions > 40 MP
                fake_im = MagicMock()
                fake_im.size = (8000, 6000)
                fake_ctx = MagicMock()
                fake_ctx.__enter__.return_value = fake_im
                fake_ctx.__exit__.return_value = False
                with patch("ollama_gui.views.components.artifact_drawer.Image.open", return_value=fake_ctx):
                    drawer.set_brain_assets(
                        [{"id": "img_big_px", "kind": "image", "name": "huge.png", "abs_path": str(img_path)}]
                    )
                    root.update()
                self.assertIsNone(drawer._brain_preview_ctk_img)
                self.assertIn("40 MP", drawer._brain_image_lbl.cget("text"))
                fake_im.copy.assert_not_called()
        finally:
            root.destroy()

    def test_set_drawer_width_updates_wraplengths_and_image_thumbnail(self) -> None:
        from ollama_gui.services.plan_tracker import PlanState, PlanStep

        root = self._make_root()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                wide_img = tmp / "wide_ref.png"
                Image.new("RGB", (900, 700), "teal").save(wide_img)

                drawer = ArtifactDrawer(root, width=380)
                drawer.set_plan(
                    PlanState(
                        goal="Refactor drawer width responsiveness",
                        steps=[PlanStep(title="Update label wraplength cleanly", status="pending")],
                        raw_markdown="1. Update label wraplength cleanly",
                    )
                )
                drawer.set_brain_assets(
                    [
                        {
                            "id": "img_w",
                            "kind": "image",
                            "name": "wide_ref.png",
                            "abs_path": str(wide_img),
                        }
                    ]
                )
                root.update()

                self.assertEqual(drawer._plan_goal_lbl.cget("wraplength"), 380 - 64)
                self.assertEqual(drawer._brain_meta_lbl.cget("wraplength"), 380 - 64)
                self.assertEqual(drawer._brain_image_lbl.cget("wraplength"), 380 - 64)
                self.assertEqual(drawer._plan_step_labels[0].cget("wraplength"), 380 - 64)

                drawer.set_drawer_width(580)
                root.update()

                self.assertEqual(drawer._plan_goal_lbl.cget("wraplength"), 580 - 64)
                self.assertEqual(drawer._brain_meta_lbl.cget("wraplength"), 580 - 64)
                self.assertEqual(drawer._brain_image_lbl.cget("wraplength"), 580 - 64)
                self.assertEqual(drawer._plan_step_labels[0].cget("wraplength"), 580 - 64)
                self.assertIsNotNone(drawer._brain_preview_ctk_img)
                tw, th = drawer._brain_preview_ctk_img.cget("size")
                self.assertGreater(tw, 324)
                self.assertLessEqual(tw, 580 - 56)
                self.assertLessEqual(th, int((580 - 56) * 0.8))
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
