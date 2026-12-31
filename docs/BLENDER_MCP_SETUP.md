# Blender MCP Setup Guide for Ollama GUI

This guide can be attached or pasted directly into **Ollama GUI → Brainstorm** so a local model (such as Gemma 4 or Qwen) can help configure and verify **Blender MCP** (`ahujasid/blender-mcp`).

---

## 1. Architecture Overview

Blender MCP connects your local LLM inside Ollama GUI to a live Blender instance in two hops:

```text
Ollama GUI (MCP Host)
  └─ STDIO JSON-RPC ──▶ `uvx blender-mcp` (MCP Server)
                           └─ TCP Socket (localhost:9876) ──▶ Blender Addon (`addon.py`)
```

- **MCP Server (`uvx blender-mcp`)**: Launched automatically over STDIO by Ollama GUI when enabled and connected.
- **Blender Addon (`addon.py`)**: Runs inside Blender 3.0+ and listens on `localhost:9876` for scene inspection, object creation, material edits, lighting, and Python script execution.

---

## 2. Prerequisites (User Steps)

1. **Install `uv` / `uvx`** (Python package & tool runner):
   - Windows PowerShell:
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   - Verify `uvx --version` works in a fresh terminal.
2. **Install Blender 3.0 or newer**:
   - Download from [blender.org](https://www.blender.org/download/).
3. **Install the Blender MCP Addon**:
   - Download `addon.py` from `https://github.com/ahujasid/blender-mcp`.
   - Open Blender → **Edit → Preferences → Add-ons → Install...** (or **Install from Disk...** in Blender 4.2+) and select `addon.py`.
   - Enable the checkbox for **Interface: Blender MCP**.
4. **Start the Addon Socket Server inside Blender**:
   - In the 3D Viewport, press **`N`** to open the right-hand sidebar.
   - Open the **BlenderMCP** tab.
   - Click **Connect to Claude** (this starts the local TCP socket listener on `localhost:9876`; keep Blender open while using the tools).

---

## 3. Instructions for the AI Assistant in Ollama GUI

When the user asks you to set up or verify Blender MCP inside Ollama GUI, follow these exact steps:

1. **Check currently registered MCP servers first**:
   - Call `list_mcp_servers()` to see whether `blender` is already configured and whether it is connected.
2. **Check if another local client already has it configured**:
   - Call `discover_local_mcp_servers()` to scan Antigravity, Claude Desktop, VSCode, Cursor, Windsurf, Claude Code, and Gemini CLI configs.
3. **Register the `blender` MCP server** (if not already configured):
   - Call:
     ```json
     add_mcp_server(
       name="blender",
       transport="stdio",
       command="uvx",
       args=["blender-mcp"],
       enabled=True
     )
     ```
   - Note: Depending on **Local Permissions**, Ollama GUI may ask the user to approve `add_mcp_server`.
4. **Tell the user to connect & verify tools**:
   - Ask the user to open the **🔌 MCP** tab in Ollama GUI (or Brainstorm **⚙ Settings → MCP Servers**), click **Connect / Test** on `blender` (or toggle it off/on), and confirm the Blender tools (such as `get_scene_info`, `create_object`, `execute_blender_code`) appear as connected.
   - Remind them that Blender must be open with **Connect to Claude** active on the **BlenderMCP** sidebar tab before calling any `mcp__blender__*` tool.

---

## 4. Test Prompts to Verify Everything Works

Once `blender` shows as **Connected** in Ollama GUI, try these prompts in Brainstorm:

- *"Get the current Blender scene info and list all objects."*
- *"Create a red metallic torus floating above the default cube and add a warm area light."*
- *"Move the camera so both the cube and torus are framed nicely, then describe the scene."*

---

## 5. Windows Troubleshooting

- **`uvx` is not recognized / file not found**:
  - Restart Ollama GUI after installing `uv` so it picks up the updated `PATH` (typically `%USERPROFILE%\.local\bin\uvx.exe` or `%USERPROFILE%\.cargo\bin\uvx.exe`).
  - If needed, pass the full path to `uvx.exe` as the `command` in **🔌 MCP** (e.g., `C:\Users\<YOU>\.local\bin\uvx.exe`).
- **Connection refused / timeout on port `9876`**:
  - Make sure Blender is running and you clicked **Connect to Claude** inside the 3D Viewport **`N`** sidebar → **BlenderMCP** tab.
  - Check that Windows Firewall or another Blender instance is not blocking `127.0.0.1:9876`.
- **Local Permissions modal blocks `add_mcp_server` or `mcp__blender__*` calls**:
  - Under **Auto**, sensitive configuration and MCP tool calls ask for a quick confirmation click. Approve the prompt, or switch **Local Permissions** to **Turbo** if you want uninterrupted Blender tool calls.
- **Alternative launch paths (`python` / `npx`)**:
  - If `uvx` is unavailable, you can clone `https://github.com/ahujasid/blender-mcp` and run it directly via your Python environment (`command`: `C:\path\to\python.exe`, `args`: `["-m", "blender_mcp.server"]` or the repo's script path), or use `uv --directory C:\path\to\blender-mcp run blender-mcp`.
