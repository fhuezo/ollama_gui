# Brainstorm Configuration & Troubleshooting Guide

Practical reference for tuning **Voice**, **Microphones**, **Barge-In**, **Permissions**, **Context Management**, **Hotkeys**, and **Call Mode** in Ollama GUI Brainstorm.

> Tip: Inside Brainstorm, the assistant can also look up any section of this guide on demand using the built-in `brainstorm_guide` tool (`noise`, `mic`, `voice`, `barge_in`, `permissions`, `context`, `hotkeys`, `call_mode`, or `all`).

---

## 1. Noisy Rooms, Keyboards & Fans (`noise`)

| Setting | Recommended Value | Why |
| --- | --- | --- |
| `vad_prob` | `0.60 – 0.75` (default `0.45`) | Raises Silero VAD confidence threshold so mechanical keyboards, fans, kids, or TV noise do not trigger transcription. |
| `silence_sec` | `1.1 – 1.3s` (default `0.9s`) | Prevents short thinking pauses from prematurely ending your utterance. |
| Global Mute | `Ctrl+Shift+M` | Mutes the mic system-wide even while typing in VSCode or another app. |

- **Whisper Hallucination Filter**: Short background bursts that slip past VAD and decode into common Whisper hallucinations (e.g. `"Thank you"`, `"Thanks for watching"`, `"[Music]"`) are filtered automatically before reaching the LLM.

---

## 2. Quiet Microphones & Input Devices (`mic`)

- **Quiet USB / Condenser Mics (e.g. TONOR, Yeti)**:
  - Lower `vad_prob` to `0.30 – 0.45` and set Windows mic gain to ~75–90%.
  - Watch the live mic level indicator in Brainstorm to verify speech peaks comfortably.
- **Wrong Input Device**:
  - Pick your primary microphone explicitly from the Mic dropdown instead of leaving a monitor/webcam mic or shifting Windows default active.
- **Mute (`Ctrl+M` / `Ctrl+Shift+M`) vs. `📵 End Call`**:
  - **Mute** pauses mic capture while keeping the call, warm model, and TTS active.
  - **`📵 End Call`** tears down hands-free listening and switches back to Text Mode.

---

## 3. Natural Voices & Whisper STT (`voice`)

### Recommended Kokoro TTS Voices
- `af_heart` (default) & `af_bella` — warm, expressive American English female voices.
- `am_michael` — clear, grounded American English male voice.
- `bf_emma` & `bm_george` — natural British English voices.
- **Speed**: `1.0x – 1.1x` sounds conversational without clipping words.

### Whisper STT Model Trade-offs
- `base.en`: Fastest load and lowest resource cost; best with clean, close mics.
- `small.en` (default): Best everyday balance of speed and coding/technical accuracy.
- `medium.en`: Highest accuracy for technical jargon and varied accents at higher compute cost.

---

## 4. Barge-In, Echo Prevention & Recovery (`barge_in`)

- **Headphones**: Keep `barge_in` **ON** so speaking immediately interrupts TTS playback.
- **Desktop Speakers (no hardware AEC)**: Turn `barge_in` **OFF** or keep `voice_sync` **ON** so speaker playback does not loop back into your microphone.
- **`▶ Continue` Recovery**: When an assistant response is interrupted (via barge-in or `Ctrl+Alt+Space`), Brainstorm records an interruption marker in the thread and displays a `▶ Continue` button to resume from where it stopped.

---

## 5. Local Tool Permissions (`permissions`)

| Mode | Behavior | Best For |
| --- | --- | --- |
| `request_review` | Prompts before shell execution or file writes outside read-only inspection. | Unfamiliar or sensitive repositories. |
| `auto` (default) | Allows standard workspace reads/edits smoothly while guarding risky actions. | Daily coding & brainstorming. |
| `turbo` | Executes tools autonomously without confirmation prompts. | Trusted local sandboxes. |

- **Settings vs. Session Pill**: Settings stores your global startup default (`local_permissions`), while the Brainstorm header pill overrides the permission mode for the active session only.

---

## 6. Context Window, Compaction, Offloading & Memory (`context`)

- **`num_ctx` & Live Context Meter**: Configure `num_ctx` (e.g. `16384`–`32768`) per model in Model Details or Launch so long coding threads do not truncate. Monitor the live context meter in Brainstorm.
- **`🗜 Compact`**: Summarizes older turns while preserving recent messages (auto-compaction also runs around 60% of `num_ctx`).
- **Automatic Tool-Output Offloading**: Outputs larger than 3,500 chars are offloaded to `~/.ollama_gui/scratch/` with a compact preview. The model can inspect slices on demand via `read_scratch` and `search_scratch`.
- **Subagents & Durable Memory**:
  - Use `run_subagent` for noisy multi-file searches without polluting the main thread.
  - Use `BRAINSTORM_MEMORY.md` (`remember_decision`) for durable project decisions.
  - Optionally enable the `memory` MCP preset (`@modelcontextprotocol/server-memory`) for a persistent local Knowledge Graph.

---

## 7. Keyboard Shortcuts & Hotkeys (`hotkeys`)

- **`Ctrl+Alt+Space`** (configurable): Push-to-talk / trigger listening or interrupt active TTS.
- **`Ctrl+M`**: Toggle microphone mute while Ollama GUI is focused.
- **`Ctrl+Shift+M`** (configurable): System-wide **Global Mute** hotkey (works while unfocused).
- **`Ctrl+V`**: Paste a clipboard screenshot/image into the Brainstorm composer.
- **`Ctrl+F`**: Search the current Brainstorm transcript.

---

## 8. Call Mode, Pre-Warming & Project Attachment (`call_mode`)

- **`📞 Start Call` / `📵 End Call`**: Switches into Live Voice Mode with connect/hang-up chimes, hands-free Silero VAD, and Kokoro TTS playback.
- **Background Pre-Warming**: Opening Brainstorm or starting a call pre-warms Whisper STT, Kokoro TTS, and the active Ollama model to eliminate cold-start delay.
- **Text Mode vs. Live Voice Mode**: Text Mode allows detailed Markdown and code blocks; Live Voice Mode keeps replies concise and conversational for natural speech.
- **`+ Project` vs. `+ Workspace`**: `+ Project` attaches a single folder (tree, `AGENTS.md`/`CLAUDE.md`, `BRAINSTORM_MEMORY.md`), whereas `+ Workspace` attaches multi-root workspace context.
