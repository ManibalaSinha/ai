#manages loading and using a local Hugging Face text-generation model. It counts prompt tokens, rejects oversized prompts, generates answers, and reports prompt and completion token usage.

from threading import Lock#Imports Python’s `Lock` synchronization primitive.
*Where:** Used for `_model_lock`.*Why:** It prevents multiple threads from loading the language model at the same time.
from app.utils.config import MAX_NEW_TOKENS, ModelUnavailableError, RAG_MAX_INPUT_TOKENS#
Imports the maximum answer length, model-unavailability exception, and default prompt-token limit.*Where:** Used throughout this file.*Why:** It centralizes runtime configuration and error handling.
CHAT_MODEL = "google/flan-t5-small"#* Defines the Hugging Face text-to-text generation model.Where:** Used by `_load_generator()`.Why:** It identifies the local model used to generate answers.
_generator = None#Initializes a module-level cached generator.Where:** At module scope.*Why:** It prevents the model and pipeline from being loaded repeatedly.
_model_lock = Lock()#
Creates a lock for model initialization.Where:** Used in `_load_generator()`.Why:** It makes the model-loading process thread-safe.

def _load_generator():#What:** Defines a private function that loads and caches the text-generation pipeline.Where:** Called by `count_tokens()`, `call_llm_with_usage()`, and `call_llm()`.*Why:** It centralizes model loading and reuses the same pipeline after the first load.
    global _generator#Declares that `_generator` refers to the module-level variable.Where:** At the beginning of `_load_generator()`.Why:** It allows the function to assign and modify the cached generator
    if _generator is None:#**What:** Checks whether the generator has already been initialized.Where:** At the beginning of `_load_generator()`.*Why:** It avoids loading the model more than once.
        with _model_lock:#Acquires the model-initialization lock.*Where:** Around generator creation.**Why:** Only one thread should initialize `_generator` at a time.
            if _generator is None:#Checks the cache again while holding the lock.*Where:** Inside `_model_lock`.*Why:** Another thread may have initialized the generator after the first check.
                try:#**What:** Begins exception handling around pipeline loading.*Where:** Inside `_load_generator()`.*Why:** Model loading can fail due to dependencies, files, downloads, or runtime errors.
                    from transformers import pipeline#*What:** Imports Hugging Face’s pipeline factory locally.*Where:** Inside `_load_generator()`.Why:** It keeps the Transformers import isolated and loads it only when the model is needed.
                    _generator = pipeline("text2text-generation", model=CHAT_MODEL)#**What:** Creates a text-to-text generation pipeline.*Where:** It assigns the pipeline to the `_generator` cache.Why:** The pipeline provides a single callable interface for generating answers with the configured model.
                except (ImportError, KeyError, OSError, RuntimeError) as exc:#Catches model-loading-related exceptions.Where:** Around pipeline creation.Why:** These exceptions can represent missing dependencies, invalid model files, download issues, or loading failures.
                    raise ModelUnavailableError(#Begins construction of the application-specific model error.Where:** Inside the exception handler.Why:** It converts low-level loading failures into a consistent service error.
                        f"Could not load local answer model {CHAT_MODEL}. "#Adds the configured model name to the error.*Where:** In `ModelUnavailableError`.*Why:** It identifies the model that failed to load.
                        "Install the project requirements and check your internet connection "#Adds troubleshooting guidance.*Where:** In the same error message.Why:** Missing packages or an unavailable initial model download can cause loading failures.
                        "for the initial model download."#**What:** Completes the loading guidance.Where:** In `ModelUnavailableError`.*Why:** It explains that the model may need to be downloaded on first use.
                    ) from exc#:** Raises `ModelUnavailableError` while preserving the original exception.*Where:** At the end of the exception handler.*Why:** It records the underlying cause for debugging while exposing a stable application error.
    return _generator# Returns the initialized or cached pipeline.
*Where:** At the end of `_load_generator()`.
*Why:** Calling functions receive a ready-to-use text-generation object

def count_tokens(text: str) -> int:#:** Defines a function that counts tokens in text.Where:** It can be called by RAG or other application code.Why:** Token counts help validate context length and model input limits.
    return len(_load_generator().tokenizer.encode(text))#Loads the pipeline and encodes the text into tokens.**Where:** In `count_tokens()`.*Why:** The function returns the number of model-specific tokens rather than characters or words.

class PromptTooLongError(ValueError):#Defines a custom exception for prompts exceeding the allowed length.Where:** Raised by `call_llm_with_usage()`.*Why:** It allows callers to distinguish oversized prompts from general model failures.
    pass


def call_llm_with_usage(#Begins the detailed LLM invocation function.Where:** Used by RAG generation and request metadata reporting.Why:** It generates an answer while reporting token usage.
    prompt: str, max_input_tokens: int = RAG_MAX_INPUT_TOKENS#Defines the prompt and maximum allowed input-token count.Where:** In `call_llm_with_usage()`.*Why:** It accepts a text prompt and uses the configured RAG limit unless callers provide an override
) -> tuple[str, int, int]:#Declares the function’s return type.Where:** The end of the function signature.Why:** It returns the generated answer, prompt-token count, and completion-token count.
    generator = _load_generator()#Loads or retrieves the cached text-generation pipeline.Where:** At the start of `call_llm_with_usage()`.*Why:** The function needs the generator and its tokenizer to validate and process the prompt.

    prompt_tokens = len(generator.tokenizer.encode(prompt))#Converts the prompt to model tokens and counts them.Where:** Immediately after loading the generator.Why:** It verifies that the prompt fits the configured input limit.
    if prompt_tokens > max_input_tokens:#Checks whether the prompt exceeds the allowed token limit.Where:** After prompt tokenization.Why:** Oversized prompts should fail before the model processes them.
        raise PromptTooLongError(#Begins construction of the oversized-prompt exception.Where:** Inside the token-limit check.Why:** It identifies invalid input instead of allowing the model to fail unexpectedly.
            f"Prompt contains {prompt_tokens} tokens; limit is {max_input_tokens}"#**What:** Reports the actual prompt length and allowed limit.Where:** In `PromptTooLongError`.*Why:** The caller receives enough information to shorten or split the prompt.
        )
    result = generator(prompt, max_new_tokens=MAX_NEW_TOKENS, truncation=False)#Sends the prompt to the text-generation pipeline.*Where:** After prompt validation.*Why:** It generates an answer up to `MAX_NEW_TOKENS` while disabling automatic prompt truncation.
    answer = result[0]["generated_text"].strip()#Extracts and trims the first generated answer.Where:** After pipeline execution.*Why:** It removes leading and trailing whitespace and returns the answer as a clean string.
    completion_tokens = len(generator.tokenizer.encode(answer, add_special_tokens=False))#Tokenizes the generated answer without special tokens and counts it.Where:** After answer extraction.*Why:** It reports the answer’s actual token usage.
    return answer, prompt_tokens, completion_tokens#What:** Returns the answer and both token counts.Where:** At the end of `call_llm_with_usage()`.Why:** Callers receive the generated text and usage data for API responses or monitoring.

def call_llm(prompt: str) -> str:#**What:** Defines a simplified text-generation function.*Where:** Used by callers that only need the generated answer.*Why:** It provides a convenient wrapper over the usage-reporting function.
    answer, _, _ = call_llm_with_usage(prompt)#Calls the detailed function and discards token counts.
*Where:** At the beginning of `call_llm()`.*Why:** This wrapper intentionally exposes only the answer text.
    return answer#Returns the generated answer.Where:** At the end of `call_llm()`.
Why:** It gives simplified callers a single-string result.