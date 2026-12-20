#manages loading and using a local Hugging Face text-generation model. It counts prompt tokens, rejects oversized prompts, generates answers, and reports prompt and completion token usage.

from threading import Lock

from app.utils.config import MAX_NEW_TOKENS, ModelUnavailableError, RAG_MAX_INPUT_TOKENS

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


def count_tokens(text: str) -> int:
    return len(_load_generator().tokenizer.encode(text))


class PromptTooLongError(ValueError):
    pass


def call_llm_with_usage(
    prompt: str, max_input_tokens: int = RAG_MAX_INPUT_TOKENS
) -> tuple[str, int, int]:
    generator = _load_generator()
    prompt_tokens = len(generator.tokenizer.encode(prompt))
    if prompt_tokens > max_input_tokens:
        raise PromptTooLongError(
            f"Prompt contains {prompt_tokens} tokens; limit is {max_input_tokens}"
        )
    result = generator(prompt, max_new_tokens=MAX_NEW_TOKENS, truncation=False)
    answer = result[0]["generated_text"].strip()
    completion_tokens = len(generator.tokenizer.encode(answer, add_special_tokens=False))
    return answer, prompt_tokens, completion_tokens


def call_llm(prompt: str) -> str:
    answer, _, _ = call_llm_with_usage(prompt)
    return answer
