#converts uploaded text into searchable numerical vectors. It extracts text from TXT and PDF files, splits text into overlapping chunks, loads a local Hugging Face embedding model, validates input sizes, and generates normalized embeddings.

import os#Imports Python’s operating-system utilities.**Where:** Used by `extract_text()`.*Why:** It determines the uploaded file’s extension.
from threading import Lock#Imports a thread lock.*Where:** Used for `_model_lock`.*Why:** It prevents multiple threads from loading the embedding model simultaneously
from typing import List#Imports the `List` type from Python’s typing module.Where:** Used in function type annotations.
*Why:** It identifies text lists and embedding lists while maintaining compatibility with older Python versions.

from app.utils.config import CHUNK_OVERLAP, CHUNK_SIZE#Imports the configured document chunk size and overlap.Where:** Used as default values in `chunk_text()`.Why:** It centralizes chunking settings in the application configuration.
from app.utils.config import ModelUnavailableError#
Imports the custom exception for unavailable models.*Where:** Used when `_load_model()` cannot load the required model.Why:** It gives the application a clear, consistent error for unavailable AI dependencies.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"#Defines the Hugging Face model identifier.Where:** Used by `_load_model()` to download and load the tokenizer and model.
Why:** This model converts text into small, suitable vector embeddings.
EMBEDDING_MAX_TOKENS = 256#Defines the maximum embedding input length.*Where:** Used by `embed_texts()`.*Why:** It prevents text longer than this model’s supported token limit from being embedded.
_model = None#Creates a module-level model cache.Where:** At the module level.*Why:** It ensures the tokenizer and model are loaded only once instead of repeatedly.
_model_lock = Lock()#Creates a lock for model initialization.Where:** Used inside `_load_model()`.Why:** It makes concurrent model loading thread-safe.


class EmbeddingInputTooLongError(ValueError):#Defines a custom exception for oversized embedding input.Where:** Raised by `embed_texts()`.*Why:** It lets API routes identify and handle overlong embeddings separately.
    pass#


def _load_model():#Begins the private embedding-model loading function.Where:** Called by `chunk_text()`, `embed_texts()`, and `embed_text()`.*Why:** It provides centralized, cached model initialization
    global _model#Declares that `_model` refers to the module-level variable.*Where:** At the start of `_load_model()`.*Why:** It allows the function to assign and update the cached model.
    if _model is None:#Checks whether the embedding model has already been loaded.Where:** At the start of `_load_model()`.Why:** It avoids unnecessary model loading.
        with _model_lock:#Acquires the thread lock.Where:** Before initializing `_model`.Why:** It ensures only one thread loads the model at a time.
            if _model is None:#Performs a second cache check while holding the lock.*Where:** Inside `_model_lock`.Why:** Another thread may have loaded the model after the first check.
                try:#Begins model-loading exception handling.*Where:** Inside `_load_model()`.*Why:** It converts dependency and loading failures into an application-specific error
                    import torch#Imports PyTorch locally.*Where:** Inside `_load_model()`.
**Why:** The model uses PyTorch for tensor operations and inference
                    from transformers import AutoModel, AutoTokenizer#Imports Hugging Face model and tokenizer classes locally.*Where:** Inside `_load_model()`.*Why:** They download or load the configured embedding model and tokenizer.

                    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)#Loads the configured Hugging Face tokenizer.Where:** Inside `_load_model()`.Why:** It converts text into model-compatible token IDs
                    model = AutoModel.from_pretrained(EMBEDDING_MODEL)#Loads the configured Hugging Face embedding model.*Where:** Inside `_load_model()`.Why:** It generates hidden-state embeddings from tokenized text
                    model.eval()#Switches the model into evaluation mode.*Where:** Immediately after loading the model.*Why:** It disables training behavior such as dropout.
                    _model = (torch, tokenizer, model)#Stores PyTorch, the tokenizer, and the model together.Where:** In the module-level `_model` cache.*Why:** It allows later functions to reuse all required embedding components.
                except (ImportError, OSError, RuntimeError) as exc:#Catches missing packages, file/network errors, and model runtime failures.Where:** Around model loading.Why:** These failures indicate that the local embedding model could not become available.
                    raise ModelUnavailableError(#Begins construction of the application-specific model error.Where:** Inside the model-loading exception handler.Why:** It gives route and service code a stable error type to catch.
                        f"Could not load local embedding model {EMBEDDING_MODEL}. "#
                        "Install the projectAdds the model name to the error message.Where:** In `ModelUnavailableError`.Why:** It identifies exactly which model failed to load. requirements and check your internet connection "
                        "for the initial model download."
                    ) from exc#Raises `ModelUnavailableError` while preserving the original exception.Where:** At the end of the model-loading error handler.Why:** It provides context for debugging without hiding the original cause.
    return _model#
Returns the cached tuple containing PyTorch, the tokenizer, and the model.Where:** At the end of `_load_model()`.Why:** Calling functions receive everything required for embedding operations.

def extract_text(file_path: str) -> str:#Defines a function that extracts text from TXT or PDF files.*Where:** It is a service utility used for uploaded documents.*Why:** Embeddings and document chunks require plain text content.
    """Extract text from a supported plain-text or PDF document."""#What:** Documents the function’s purpose.Where:** Inside `extract_text()`.Why:** It states that only TXT and PDF extraction are supported
    ext = os.path.splitext(file_path)[1].lower()#Separates the file path from its extension and converts it to lowercase.Where:** The first statement in `extract_text()`.*Why:** It allows `.TXT` and `.PDF` files to receive the same handling as lowercase extensions.
    if ext == ".txt":#Checks whether the file is a TXT document.*Where:** Immediately after extension detection.Why:** TXT files require plain-text file reading rather than PDF parsing.
        try:#Begins exception handling for TXT reading.Where:** Inside the TXT branch.*Why:** Reading text files can fail when they are not valid UTF-8.
            with open(file_path, "r", encoding="utf-8") as file:#Opens the file for UTF-8 text reading.Where:** Inside the TXT branch.Why:** It ensures consistent decoding and safely closes the file after reading.
                return file.read()#Reads and returns the complete file content.Where:** Inside the open-file block.Why:** The RAG pipeline requires the document as a string.
        except UnicodeDecodeError as exc:#Catches invalid UTF-8 text decoding.Where:** Around TXT file reading.*Why:** It provides a clearer domain error instead of exposing Python’s low-level decode failure.
            raise ValueError("Text files must be encoded as UTF-8") from exc#Raises a clear value error for invalid TXT encoding.*Where:** Returned to the upload or processing caller.*Why:** It tells the caller exactly how the uploaded file must be encoded.
    if ext == ".pdf":#Checks whether the file is a PDF document.*Where:** After TXT processing.*Why:** PDF files require a PDF library instead of normal text-file reading.
        from pypdf import PdfReader#Imports PDF reader support locally.*Where:** Inside the PDF branch.Why:** It keeps the PDF dependency isolated until a PDF is actually processed
        from pypdf.errors import PdfReadError#**What:** Imports the PDF parsing exception type.Where:** Inside the PDF branch.*Why:** It allows unreadable PDF files to receive a clear application error

        try:#**What:** Begins PDF-reading exception handling.*Where:** Around PDF parsing.Why:** PDFs can be encrypted, corrupted, or structurally invalid.
            reader = PdfReader(file_path)#**What:** Creates a PDF reader for the uploaded file.Where:** Inside the PDF branch.Why:** It exposes the PDF’s pages for text extraction.
            return "\n".join(page.extract_text() or "" for page in reader.pages)#
        except Extracts text from every page and joins the results with newline characters.

**Where:** Inside the PDF branch.

**Why:** It converts a multi-page PDF into one searchable text string.
 as exc:
            raise ValueError("The uploaded PDF could not be read") from exc#Raises a clear error for unreadable PDFs.**Where:** Returned to the upload handler.**Why:** It gives the caller a useful explanation.
    raise ValueError(f"Unsupported file type: {ext}")#**What:** Raises an error for every extension other than TXT or PDF.**Where:** At the end of `extract_text()`.Why:** The service does not support arbitrary binary or document formats.


def chunk_text(#Begins the text-chunking function.*Where:** Used before embedding uploaded document text.Why:** Large documents must be split into model-sized pieces.
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[str]:#Defines the text and chunking parameters.*Where:** In `chunk_text()`.Why:** It uses configured defaults but allows callers to override chunk size and overlap.
    """Split text into model-token chunks with overlap to preserve boundary context."""#Documents the chunking behavior.Where:** Inside `chunk_text()`.Why:** It explains that chunks overlap to preserve context at boundaries.
    if chunk_size <= 0:#
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    _, tokenizer, _ = _load_model()
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(tokens), step):
        chunks.append(
            tokenizer.decode(
                tokens[start : start + chunk_size],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
        )
        if start + chunk_size >= len(tokens):
            break
    return chunks


def embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """Generate normalized local embeddings in bounded batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if not texts:
        return []

    torch, tokenizer, model = _load_model()
    vectors = []
    for start in range(0, len(texts), batch_size):
        inputs = tokenizer(
            texts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        if inputs["input_ids"].shape[1] > EMBEDDING_MAX_TOKENS:
            raise EmbeddingInputTooLongError(
                f"Embedding input exceeds the {EMBEDDING_MAX_TOKENS}-token model limit"
            )
        with torch.inference_mode():
            token_embeddings = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
            embedding = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
        vectors.extend(embedding.tolist())
    return vectors


def embed_text(text: str) -> List[float]:
    """Generate a local embedding with a Hugging Face Transformers model."""
    return embed_texts([text])[0]
