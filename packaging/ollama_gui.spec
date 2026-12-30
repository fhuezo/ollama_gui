# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the Windows distribution of Ollama GUI."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parent
ENTRY = str(ROOT / "ollama_gui" / "app.py")
ICON = str(ROOT / "ollama_gui" / "assets" / "app_icon.ico")

datas = collect_data_files("customtkinter")
datas += [(str(ROOT / "ollama_gui" / "assets"), "ollama_gui/assets")]
binaries = []
hiddenimports = []

for _pkg in (
    "sounddevice",
    "_sounddevice_data",
    "faster_whisper",
    "ctranslate2",
    "kokoro_onnx",
    "onnxruntime",
    "espeakng_loader",
    "phonemizer",
    "tokenizers",
    "pystray",
):
    try:
        _d, _b, _h = collect_all(_pkg)
        datas += _d
        binaries += _b
        hiddenimports += _h
    except Exception:
        try:
            datas += collect_data_files(_pkg)
        except Exception:
            pass
        try:
            binaries += collect_dynamic_libs(_pkg)
        except Exception:
            pass

a = Analysis(
    [ENTRY],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OllamaGUI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="OllamaGUI",
)
