## Description
Briefly explain the changes introduced by this pull request.

## Type of Change
- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature (non-breaking change adding functionality)
- [ ] Refactoring / Code cleanup
- [ ] UI / Styling improvement
- [ ] Documentation update
- [ ] Test addition / enhancement

## Testing & Verification
Explain how you tested your changes:
- [ ] Ran unit tests: `pytest tests/ -v`
- [ ] Verified non-blocking UI launch: `python -c "from ollama_gui.app import OllamaGUI; app = OllamaGUI(); app.update(); app.destroy()"`
- [ ] Tested with live Ollama instance at `http://localhost:11434`
- [ ] Verified dark mode appearance and layout alignment

## Screenshots (if applicable)
Add before/after screenshots for UI adjustments.

## Checklist
- [ ] My code follows the project's styling and typing guidelines (`from __future__ import annotations`).
- [ ] I have maintained thread safety (no network calls on the main thread; no UI modifications from worker threads).
- [ ] I have updated relevant documentation (`README.md`, `AGENTS.md`, `ARCHITECTURE.md`).
