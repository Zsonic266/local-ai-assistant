# Local AI Coding Assistant

A specialized local AI coding assistant powered by **Ollama** (`qwen2.5-coder:1.5b`) and a custom **Gradio** web interface, running entirely on your local machine.

## Prerequisites

- [Python 3.10+](https://www.python.org/downloads/)
- [Ollama](https://ollama.com/) installed and running locally

## Setup

1. **Pull the local model with Ollama:**
   ```bash
   ollama pull qwen2.5-coder:1.5b
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Make sure Ollama is running (`ollama serve` or the Ollama desktop app), then launch the Gradio app:

```bash
python app/main.py
```

Open the local URL printed in the terminal (default: `http://127.0.0.1:7860`).

### Configuration (Optional)

You can override the default model or Ollama host with environment variables:

- `OLLAMA_MODEL` (default: `qwen2.5-coder:1.5b`)
- `OLLAMA_HOST` (default: `http://127.0.0.1:11434`)
