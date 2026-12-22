#provides small helpers for recording query timing and LLM token usage through Python’s logging system.
import time#Imports Python’s time module.Where:** Used by `log_request()` and `log_response()`.Why:** It obtains Unix timestamps for measuring request latency
import logging#Imports Python’s standard logging module.Where:** Used to configure logging and write response data.Why:** It provides a configurable output mechanism instead of printing logs directly.
logging.basicConfig(level=logging.INFO)#Configures the application’s root logger to show informational messages.Where:** Executed once when `app/utils/logger.py` is imported.Why:** It ensures calls to `logging.info()` are enabled and displayed at the default INFO level.
def log_request(query: str):#Defines a function that starts request logging.Where:** The function is available wherever `app.utils.logger` is imported.Why:** It records the query and the time at which request processing began.
    return {#Begins creating a dictionary containing request information.Where:** At the end of `log_request()`.Why:** It provides a mutable log record that can be updated after the response is generated.
        "query": query,#Stores the submitted query.Where:** Inside the request log dictionary.Why:** It associates the timing record with the requested text.
        "start_time": time.time()#Stores the current Unix timestamp.Where:** In the request log dictionary.Why:** It provides the starting point for a later latency calculation.
    }

def log_response(log_data, response: str):#Defines a function that completes and logs a request record.Where:** It accepts the dictionary returned by `log_request()`.Why:** It adds the response text, end timestamp, and elapsed latency.
    log_data["response"] = response#Adds the generated response to the existing log dictionary.Where:** Inside `log_response()`.Why:** It associates the returned answer with the original query and start time.
    log_data["end_time"] = time.time()#Records the Unix timestamp after answer generation.Where:** Inside `log_response()`.Why:** It provides the endpoint for latency calculation.
    log_data["latency"] = log_data["end_time"] - log_data["start_time"]#Calculates elapsed response time.Where:** Inside `log_response()`.Why:** It subtracts the start timestamp from the end timestamp to produce latency in seconds.
    logging.info(log_data)#Sends the completed log dictionary to Python’s logging system.Where:** After the response and latency fields are calculated.Why:** It records the query lifecycle at INFO level for later console or file logging.
    return log_data#Returns the completed log dictionary.Where:** At the end of `log_response()`.Why:** It allows callers to inspect or reuse the logged timing information.
def log_llm_usage(response):#Defines a function that extracts LLM token usage.Where:** It expects an object containing `response_metadata`.Why:** It converts provider-specific usage metadata into a small, consistent dictionary.
    usage = response.response_metadata.get("token_usage", {})#Reads token usage from the response metadata.Where:** Inside `log_llm_usage()`.Why:** It defaults to an empty dictionary if `token_usage` is absent.
    return {#Begins creating the token-usage dictionary.Where:** At the end of `log_llm_usage()`.Why:** It exposes prompt and completion token counts in a uniform format.
        "prompt_tokens": usage.get("prompt_tokens"),#Extracts the prompt-token count.Where:** Inside the token-usage dictionary.Why:** It reports how many input tokens were processed.
        "completion_tokens": usage.get("completion_tokens")# Extracts the generated completion-token count.*Where:** Inside the token-usage dictionary.*Why:** It reports how many output tokens were generated.
    }

