"""Pure-Python Brainstorm configuration & troubleshooting guide."""

from __future__ import annotations

GUIDE_TOPICS: dict[str, str] = {
    "noise": (
        "### Noisy Rooms, Keyboards & Fans\n"
        "- **VAD Probability (`vad_prob`)**: Raise to `0.60–0.75` (default `0.45`) in Brainstorm "
        "voice controls so Silero VAD ignores mechanical keyboards, PC fans, kids, or TV chatter.\n"
        "- **End-of-Speech Pause (`silence_sec`)**: Increase to `1.1–1.3s` (default `0.9s`) if brief "
        "pauses mid-sentence are cutting you off, or lower to `0.7s` in quiet rooms.\n"
        "- **Smart Turn Intonation (`smart_turn` / `brainstorm_smart_turn`)**: Enabled by default; "
        "uses a ~8 MB CPU ONNX model to detect end-of-turn cadence on pauses so complete sentences "
        "send quickly (~0.38s) while trailing thoughts stay open instead of cutting you off.\n"
        "- **Global Mute Hotkey (`Ctrl+Shift+M`)**: Works even when Ollama GUI is unfocused "
        "(such as while typing in VSCode or playing a game) so background clatter never triggers STT.\n"
        "- **Whisper Hallucination Filter**: Short background bursts that slip past VAD and decode "
        "as common Whisper artifacts (e.g. 'Thank you', 'Thanks for watching', '[Music]') are "
        "filtered automatically before reaching the LLM."
    ),
    "mic": (
        "### Quiet Microphones, Input Device & Mute vs. End Call\n"
        "- **Quiet USB / Condenser Mics (e.g. TONOR, Blue, Yeti)**: Lower `vad_prob` to `0.30–0.45` "
        "and make sure Windows input gain is 75–90%. Watch the live mic level bar when speaking.\n"
        "- **Wrong Input Device**: Open the Mic dropdown in the Brainstorm voice bar and explicitly "
        "select your primary USB mic instead of a monitor/webcam mic or 'Default' if Windows switched it.\n"
        "- **Mute (`Ctrl+M` / `Ctrl+Shift+M`) vs. `📵 End Call`**: Mute pauses microphone capture "
        "while keeping the call session, pre-warmed model, and TTS playback alive. `📵 End Call` "
        "tears down hands-free listening and returns to Text Mode."
    ),
    "voice": (
        "### Natural Voices (Kokoro TTS) & Whisper STT Accuracy\n"
        "- **Recommended Kokoro Voices**:\n"
        "  - `af_heart` (default) & `af_bella` — warm, expressive American English female voices.\n"
        "  - `am_michael` — clear, grounded American English male voice.\n"
        "  - `bf_emma` & `bm_george` — natural British English voices.\n"
        "- **Playback Speed**: `1.0x`–`1.1x` feels conversational without sounding rushed.\n"
        "- **Whisper STT Model Trade-offs**:\n"
        "  - `base.en` — fastest startup and lowest VRAM/CPU usage; good for crisp mics.\n"
        "  - `small.en` (default) — best balance of accuracy and latency for coding terms.\n"
        "  - `medium.en` — highest accuracy for technical jargon and accents, heavier compute."
    ),
    "barge_in": (
        "### Barge-In, Echo Prevention & Interrupt Recovery\n"
        "- **Headphones vs. Desktop Speakers**: Enable `barge_in` when wearing headphones so you can "
        "interrupt the assistant mid-sentence by speaking. If using desktop speakers without AEC, "
        "turn `barge_in` **OFF** or enable `voice_sync` so speaker audio does not self-trigger STT.\n"
        "- **`voice_sync`**: Synchronizes speech playback turns cleanly with microphone listening so "
        "half-duplex speaker setups stay echo-free.\n"
        "- **`▶ Continue` Recovery**: When you interrupt an answer (via barge-in or `Ctrl+Alt+Space`), "
        "the interrupted response is marked in conversation memory and a `▶ Continue` button appears "
        "so you can resume the unfinished thought with one click."
    ),
    "permissions": (
        "### Local Tool Permissions (`request_review` / `auto` / `turbo`)\n"
        "- **`request_review`**: Prompts before running shell commands or modifying files outside "
        "safe read-only inspection. Best for unfamiliar repos.\n"
        "- **`auto` (default)**: Allows standard workspace reads/edits and safe checks smoothly while "
        "still guarding destructive or high-risk actions.\n"
        "- **`turbo`**: Fast autonomous execution without confirmation prompts for trusted local sandboxes.\n"
        "- **Settings Default vs. Session Pill**: Settings defines your global startup default "
        "(`local_permissions`); the permission pill in Brainstorm overrides it for the current session only."
    ),
    "context": (
        "### Context Window, Compaction, Offloading & Memory\n"
        "- **`num_ctx` & Live Context Meter**: Set a larger `num_ctx` (e.g. `16384`–`32768`) per model "
        "in Model Details / Launch so coding sessions do not truncate. Watch the live context meter "
        "bar to see token pressure before Ollama slows down.\n"
        "- **`🗜 Compact`**: Summarizes older turns cleanly while keeping recent messages intact "
        "(auto-compaction also triggers automatically around 60% of `num_ctx`).\n"
        "- **Automatic Tool-Output Offloading**: Large command or file outputs (>3500 chars) are "
        "saved to `~/.ollama_gui/scratch/` with a compact preview; models inspect them selectively "
        "with `read_scratch` and `search_scratch` instead of bloating chat history.\n"
        "- **Subagents & Durable Memory**: Use `run_subagent` for noisy multi-file searches, "
        "`BRAINSTORM_MEMORY.md` (`remember_decision`) for project facts, and the optional `memory` "
        "MCP server (`@modelcontextprotocol/server-memory`) for a persistent Knowledge Graph."
    ),
    "hotkeys": (
        "### Keyboard Shortcuts & Hotkeys\n"
        "- **`Ctrl+Alt+Space`** (configurable): Push-to-talk / trigger listening or interrupt active TTS.\n"
        "- **`Ctrl+M`**: Toggle microphone mute when the Ollama GUI window is focused.\n"
        "- **`Ctrl+Shift+M`** (configurable): System-wide **Global Mute** hotkey — works even when "
        "Ollama GUI is minimized or unfocused.\n"
        "- **`Ctrl+V`**: Paste a clipboard image/screenshot directly into the Brainstorm composer.\n"
        "- **`Ctrl+F`**: Search the active Brainstorm transcript."
    ),
    "call_mode": (
        "### Call Mode, Pre-Warming & Project Attachment\n"
        "- **`📞 Start Call` / `📵 End Call`**: Enters Live Voice Mode — plays a connect chime, "
        "activates hands-free VAD listening + Kokoro TTS, and keeps responses concise and spoken-friendly. "
        "Ending the call plays a hang-up chime and returns to Text Mode.\n"
        "- **Background Pre-Warming**: Opening Brainstorm or starting a call pre-warms Whisper STT, "
        "Kokoro TTS, and the selected Ollama model so the first turn responds immediately.\n"
        "- **Text Mode vs. Live Voice Mode**: Text Mode favors fuller structured answers and code blocks; "
        "Live Voice Mode instructs the model to speak naturally without reading raw Markdown/symbols aloud.\n"
        "- **`+ Project` vs. `+ Workspace`**: `+ Project` attaches a single repository/folder with its "
        "directory tree, `AGENTS.md`/`CLAUDE.md` rules, and `BRAINSTORM_MEMORY.md`; `+ Workspace` mounts "
        "multi-root workspace context when collaborating across related directories."
    ),
    "search": (
        "### Web Search Engine, Anti-Poisoning & Free-Tier API Providers\n"
        "- **`Auto (Free)` (default)**: Zero-config cascade — Bing RSS → DuckDuckGo HTML → Wikipedia OpenSearch.\n"
        "- **Anti-Poisoning Filter**: Automatically detects and discards unrelated Bing anti-bot/honeypot "
        "results (e.g. Google Translate/Classroom or Microsoft Login links with zero query token overlap) and "
        "falls through to DuckDuckGo/Wikipedia, or returns a clear filtered error if all fallbacks miss.\n"
        "- **Optional Free-Tier API Keys** (`Brainstorm → Settings → Agent & Models → Web Search Engine`):\n"
        "  - **Tavily** (`TAVILY_API_KEY`): 1,000 AI searches/month free, no credit card (`app.tavily.com`).\n"
        "  - **Serper (Google)** (`SERPER_API_KEY`): 2,500 real Google searches free (`serper.dev`).\n"
        "  - **Brave** (`BRAVE_API_KEY`): $5/mo free credit (~1,000 queries) at `api.search.brave.com`.\n"
        "  - **Ollama Web** (`OLLAMA_API_KEY`): Uses your Ollama cloud API key (`ollama.com/settings/keys`).\n"
        "- **Automatic Fallback**: If a configured API provider is missing a key or errors, `web_search` "
        "falls back smoothly to the free cascade without exposing your API key."
    ),
}


def get_guide_section(topic: str = "all") -> str:
    """Return a formatted Brainstorm configuration & troubleshooting section.

    Args:
        topic: One of the keys in ``GUIDE_TOPICS`` or ``"all"``.

    Returns:
        Markdown-formatted guide text, or a helpful error listing valid topics.
    """
    key = (topic or "all").strip().lower()
    if key == "all":
        return "\n\n".join(GUIDE_TOPICS.values())
    if key in GUIDE_TOPICS:
        return GUIDE_TOPICS[key]

    valid = ", ".join(["all", *GUIDE_TOPICS.keys()])
    return f"Unknown guide topic: {topic!r}. Valid topics: {valid}."
