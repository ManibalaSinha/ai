from threading import Lock

from app.utils.config import ModelUnavailableError

CHAT_MODEL = "google/flan-t5-small"
_generator = None
_model_lock = Lock()


def _load_generator():
    global _generator
    if _generator is None:
        with _model_lock:
            if _generator is None:
                try:
                    from transformers import pipeline

                    _generator = pipeline("text2text-generation", model=CHAT_MODEL)
                except (ImportError, KeyError, OSError, RuntimeError) as exc:
                    raise ModelUnavailableError(
                        f"Could not load local answer model {CHAT_MODEL}. "
                        "Install the project requirements and check your internet connection "
                        "for the initial model download."
                    ) from exc
    return _generator


def call_llm(prompt: str) -> str:
    generator = _load_generator()
    result = generator(prompt, max_new_tokens=128, truncation=True)
    return result[0]["generated_text"].strip()
