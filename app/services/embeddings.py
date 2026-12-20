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
    if chunk_size <= 0:#Checks that chunk size is positive.*Where:** At the start of `chunk_text()`.*Why:** A zero or negative chunk size would make chunk iteration invalid.
        raise ValueError("chunk_size must be greater than zero")#Raises an error for invalid chunk size.*Where:** Immediately after the validation check.**Why:** It fails fast with a clear configuration or caller error.
    if overlap < 0 or overlap >= chunk_size:#
Validates the overlap against the chunk size.*Where:** After chunk-size validation.*Why:** Overlap must be non-negative and smaller than one full chunk.
        raise ValueError("overlap must be between zero and chunk_size - 1")#Raises an error for invalid overlap.Where:** Immediately after overlap validation.**Why:** It prevents an overlap that would create zero or backward-moving chunk steps.

    _, tokenizer, _ = _load_model()#Loads the tokenizer while ignoring the unused PyTorch and model objects.Where:** At the start of text chunking.*Why:** Token boundaries are required to split text accurately for the embedding model.
    tokens = tokenizer.encode(text, add_special_tokens=False)#Converts text into token IDs without special model tokens.Where:** Inside `chunk_text()`.Why:** It measures and divides the document according to model tokens rather than character counts.
    if not tokens:#**What:** Checks whether the text produced no tokens.*Where:** Immediately after encoding.*Why:** Empty or whitespace-only text cannot generate meaningful chunks.
        return []#Returns an empty chunk list.Where:** When no tokens exist.*Why:** It prevents the chunk loop from processing nonexistent content.
    step = chunk_size - overlap#Calculates how far the chunk window moves each iteration.*Where:** After token validation.*Why:** It produces overlapping chunks while ensuring the window advances by a positive amount.
    chunks = []#Creates the output chunk list.**Where:** Before entering the chunk loop.Why:** It accumulates the decoded text chunks.
    for start in range(0, len(tokens), step):#Iterates over token positions using the calculated step.*Where:** Around chunk creation.*Why:** Each iteration begins a new chunk at an overlapping token offset.
        chunks.append(#**What:** Begins adding a decoded chunk to the result list.*Where:** At each loop position.*Why:** The service stores chunk text for later embedding.
            tokenizer.decode(#**What:** Converts a token slice back into readable text.*Where:** Inside `chunks.append()`.*Why:** Embedding and storage operate on text rather than raw token IDs.
                tokens[start : start + chunk_size],#Selects one overlapping slice of tokens.*Where:** Passed to `tokenizer.decode()`.*Why:** It limits each chunk to the configured token size.
                skip_special_tokens=True,#
               Removes special tokens during decoding.Where:** In `tokenizer.decode()`.**Why:** The resulting text should contain document content rather than model-control tokens.
 clean_up_tokenization_spaces=True,#Enables cleaner tokenized-space reconstruction.Where:** In `tokenizer.decode()`.*Why:** It improves human-readable spacing in decoded chunks.
            )
        )
        if start + chunk_size >= len(tokens):#Checks whether the current chunk reaches or passes the final token.**Where:** After appending each chunk.*Why:** It prevents generating a redundant final chunk once the document is covered.
            break#Stops the chunking loop.Where:** When the end of the token sequence has been reached.Why:** It avoids unnecessary extra loops or empty tail chunks.
    return chunks#
**What:** Returns all generated text chunks.**Where:** At the end of `chunk_text()`.Why:** The upload pipeline embeds and stores these chunks.

def embed_texts(texts: List[str], batch_size:#**What:** Defines the batch embedding function.**Where:** Used for document chunks and direct text embedding.
**Why:** It converts text batches into normalized float vectors.
 int = 32) -> List[List[float]]:
    """Generate normalized local embeddings in bounded batches."""#Documents the function’s purpose.**Where:** Inside `embed_texts()`.**Why:** It explains that batching prevents memory-heavy processing and output vectors are normalized.
    if batch_size <= 0:#Validates that batch size is positive.*Where:** At the start of `embed_texts()`.*Why:** A zero or negative batch size cannot define valid batch ranges.
        raise ValueError("batch_size must be greater than zero")#Raises an error for invalid batch size.*Where:** After batch-size validation.*Why:** It provides an explicit configuration error.
    if not texts:#**What:** Checks whether there are any texts to embed.*Where:** After batch-size validation.*Why:** An empty input should not trigger model loading or tensor operations.
        return []#Returns an empty embedding list.*Where:** When `texts` is empty.Why:** It keeps the output type consistent and avoids unnecessary work.

    torch, tokenizer, model = _load_model()#
Loads the cached PyTorch module, tokenizer, and model.*Where:** Before generating vectors.*Why:** All three objects are required for batched embedding generation.
    vectors = []#What:** Initializes the output vector list.*Where:** Before entering the batch loop.*Why:** It accumulates one embedding per input text.
    for start in range(0, len(texts), batch_size):#Iterates through text indexes in batches.Where:** Around embedding generation.Why:** It limits memory usage and processing size.
        inputs = tokenizer(#Begins tokenizing one batch of texts.*Where:** At each loop iteration.*Why:** The model requires tensors rather than raw strings.
            texts[start : start + batch_size],#**What:** Selects the texts belonging to the current batch.**Where:** Passed to the tokenizer.*Why:** It divides the complete input list into bounded batches.
            return_tensors="pt",#Requests PyTorch tensor output.Where:** In the tokenizer call.*Why:** The embedding model and normalization operations use PyTorch tensors.
            padding=True,#:** Pads shorter sequences within the batch to one common length.Where:** In the tokenizer call.Why:** PyTorch tensors require equal sequence dimensions across the batch.
            truncation=False,#Prevents automatic text truncation.*Where:** In the tokenizer call.**Why:** Oversized input must be detected and rejected explicitly
        )
        if inputs["input_ids"].shape[1] > EMBEDDING_MAX_TOKENS:#Checks the longest tokenized batch sequence.*Where:** Immediately after tokenization.Why:** It prevents text from exceeding the configured model limit.
            raise EmbeddingInputTooLongError(#:** Begins a custom exception for oversized embedding input.*Where:** Inside the token-length check.*Why:** The caller needs to distinguish this error from unrelated service failures
                f"Embedding input exceeds the {EMBEDDING_MAX_TOKENS}-token model limit"#**What.Adds the configured limit to the error message.Where:** In `EmbeddingInputTooLongError`.Why:** It tells the caller precisely which limit was exceeded.
            )
        with torch.inference_mode():#Begins an inference-only PyTorch block.*Where:** Around model execution.Why:** It disables gradient tracking and reduces memory usage.
            token_embeddings = model(**inputs).last_hidden_state#**What:** Runs the model and extracts token-level hidden states.*Where:** Inside `torch.inference_mode()`.*Why:** These states provide numerical representations for each input token
            mask = inputs["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)#Creates an attention mask with an extra dimension and matching embedding type.*Where:** After obtaining token embeddings.*Why:** It prevents padding tokens from influencing the final sentence vector.
            embedding = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)#Performs masked mean pooling.**Where:** Immediately after constructing the mask.*Why:** It averages real token embeddings into one vector per text while ignoring padding.
            embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)#Normalizes each embedding vector to unit length.*Where:** After mean pooling.*Why:** Normalized vectors improve cosine-based similarity and vector search behavior.
        vectors.extend(embedding.tolist())#Converts the PyTorch vectors into ordinary nested Python lists.*Where:** After normalization.Why:** It makes the embeddings serializable and easier for storage or database libraries to consume.
    return vectors#Returns all generated embeddings.*Where:** At the end of `embed_texts()`.*Why:** It provides one float vector for each non-empty input text.

def embed_text(text: str) -> List[float]:#Defines a convenience function for embedding one text string.Where:** Used when a single query or document text needs an embedding.Why:** It avoids requiring callers to manage a list and batch.
    """Generate a local embedding with a Hugging Face Transformers model."""#Documents the single-text embedding behavior.*Where:** Inside `embed_text()`.Why:** It identifies the function as a Hugging Face local embedding wrapper.
    return embed_texts([text])[0]#
Wraps the text in a list, generates its embedding, and returns the first vector.Where:** In `embed_text()`.Why:** It reuses the tested batch implementation while providing a single-vector API.