"""Local AI Coding Assistant powered by Ollama and Gradio."""

import os
from collections.abc import Iterator

import gradio as gr
import ollama

DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:1.5b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_SYSTEM_PROMPT = (
    "You are a specialized local coding assistant. "
    "Write clean, well-structured functions with type hints, docstrings, "
    "and concise usage examples when helpful."
)

EXAMPLE_PROMPTS = [
    "Write a Python function to validate email addresses using regex, with type hints and a docstring.",
    "Write a Python function that merges two sorted lists into one sorted list without using built-in sort().",
    "Write a Python function to compute the Fibonacci sequence up to n terms using memoization.",
]


def _normalize_content(content: object) -> str:
    """Extract plain text from a Gradio Chatbot message content payload."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(part for part in parts if part)
    return str(content)


def build_messages(
    history: list[dict],
    user_message: str,
    system_prompt: str,
) -> list[dict[str, str]]:
    """Build the Ollama chat payload from system prompt, history, and new input."""
    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    for item in history:
        role = item.get("role")
        if role in {"user", "assistant"}:
            messages.append(
                {"role": role, "content": _normalize_content(item.get("content", ""))}
            )

    messages.append({"role": "user", "content": user_message})
    return messages


def stream_response(
    user_message: str,
    history: list[dict],
    system_prompt: str,
    temperature: float,
) -> Iterator[tuple[str, list[dict]]]:
    """Stream a coding assistant response from the local Ollama server."""
    prompt = user_message.strip()
    if not prompt:
        yield "", history
        return

    updated_history = list(history) + [{"role": "user", "content": prompt}]
    yield "", updated_history

    client = ollama.Client(host=OLLAMA_HOST)
    payload = build_messages(history, prompt, system_prompt)
    assistant_reply = ""

    try:
        stream = client.chat(
            model=DEFAULT_MODEL,
            messages=payload,
            stream=True,
            options={"temperature": float(temperature)},
        )
        for chunk in stream:
            delta = chunk.get("message", {}).get("content", "")
            if delta:
                assistant_reply += delta
                yield "", updated_history + [
                    {"role": "assistant", "content": assistant_reply}
                ]
    except ollama.ResponseError as exc:
        error_msg = (
            f"**Ollama Error:** {exc.error}\n\n"
            f"Make sure `{DEFAULT_MODEL}` is pulled (`ollama pull {DEFAULT_MODEL}`)."
        )
        yield "", updated_history + [{"role": "assistant", "content": error_msg}]
    except Exception as exc:  # noqa: BLE001
        error_msg = (
            f"**Connection Error:** Could not reach Ollama at `{OLLAMA_HOST}`.\n\n"
            f"Details: `{exc}`\n\nStart Ollama with `ollama serve` and try again."
        )
        yield "", updated_history + [{"role": "assistant", "content": error_msg}]


def create_app() -> gr.Blocks:
    """Create and configure the Gradio interface."""
    with gr.Blocks(title="Local AI Coding Assistant") as demo:
        gr.Markdown(
            f"# Local AI Coding Assistant\n"
            f"Running locally via **Ollama** (`{DEFAULT_MODEL}`) at `{OLLAMA_HOST}`."
        )

        chatbot = gr.Chatbot(
            label="Assistant",
            height=500,
        )

        with gr.Row():
            prompt_box = gr.Textbox(
                label="Prompt",
                placeholder="Ask me to write, explain, or refactor a function...",
                lines=2,
                scale=5,
            )
            send_btn = gr.Button("Send", variant="primary", scale=1)

        with gr.Row():
            clear_btn = gr.Button("Clear Chat")

        with gr.Accordion("Model & Prompt Settings", open=False):
            system_prompt = gr.Textbox(
                label="System Prompt",
                value=DEFAULT_SYSTEM_PROMPT,
                lines=3,
            )
            temperature = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=0.2,
                step=0.05,
                label="Temperature",
            )

        gr.Examples(
            examples=[[ex] for ex in EXAMPLE_PROMPTS],
            inputs=[prompt_box],
            label="Example Prompts",
        )

        inputs = [prompt_box, chatbot, system_prompt, temperature]
        outputs = [prompt_box, chatbot]

        send_btn.click(stream_response, inputs=inputs, outputs=outputs)
        prompt_box.submit(stream_response, inputs=inputs, outputs=outputs)
        clear_btn.click(lambda: ("", []), outputs=outputs)

    return demo


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft())
