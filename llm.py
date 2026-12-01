"""
llm.py - talk to the LLM.

    import llm
    reply = llm.chat([{"role": "user", "content": "Say hello in Arabic"}])

Which LLM answers is decided by LLM_PROVIDER in config.py. All providers speak the same
"OpenAI-compatible" API, so this file never changes when you switch provider.
"""
import os
import sys
import time

from openai import (APIConnectionError, APIStatusError, APITimeoutError, InternalServerError, OpenAI,
                    RateLimitError)

import config

_clients = {}  # one client per provider, created the first time it is needed


def get_api_key(name):
    """Find an API key in the .env file or the environment."""
    if name is None:  # local models need no key
        return "not-needed"
    from dotenv import load_dotenv
    load_dotenv(config.ROOT / ".env", override=True)  # copies the lines of .env into os.environ (if it exists)
    if os.environ.get(name):
        return os.environ[name]
    raise RuntimeError(f"No {name} found. Add a line {name}=<your key> to .env")


def get_client():
    """The OpenAI-compatible client for the provider chosen in config.py."""
    name = config.LLM_PROVIDER
    provider = config.PROVIDERS[name]
    key = get_api_key(provider["key_name"])  # read every time, so a replaced key is used at once
    if name not in _clients or _clients[name].api_key != key:
        # max_retries=0: the library would quietly retry failed calls. We retry ourselves
        # so that we can see every failure and every retry.
        _clients[name] = OpenAI(base_url=provider["base_url"], api_key=key, max_retries=0)
    return _clients[name]


class EmptyReplyError(Exception):
    """The provider answered, but with no reply text (no choices, or empty content). OpenRouter does this
    when an upstream model fails; without this check it surfaced as "'NoneType' object is not subscriptable"."""


def chat(messages):
    """Send chat messages to the LLM and return its reply as text (one try, no retries).
    Raises EmptyReplyError when the reply has no text."""
    provider = config.PROVIDERS[config.LLM_PROVIDER]
    response = get_client().chat.completions.create(
        model=provider["model"],
        messages=messages,
        max_tokens=config.MAX_OUTPUT_TOKENS,
        timeout=config.LLM_TIMEOUT_SECONDS,  # give up on this call after this many seconds
        **provider.get("options", {}),
    )
    choices = getattr(response, "choices", None)
    message = getattr(choices[0], "message", None) if choices else None
    content = getattr(message, "content", None)
    if not content or not content.strip():
        detail = getattr(response, "error", None)
        raise EmptyReplyError("the language model sent an empty reply"
                              + (f" (provider error: {str(detail)[:200]})" if detail else ""))
    return content


# Errors worth trying again: too many requests (429), too slow, network problem, server error (5xx),
# an empty reply (usually a passing upstream failure).
RETRY_ERRORS = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError, EmptyReplyError)


IN_FLIGHT_REASON = "in_flight_budget_exhausted"  # OpenRouter 402: too many requests in flight for the balance
IN_FLIGHT_WAITS = (10, 15, 20)                  # seconds: in-flight requests need time to settle


def is_in_flight_402(error):
    """A 402 that only means "too many requests in flight right now" (temporary), not "no credits"."""
    if not isinstance(error, APIStatusError) or error.status_code != 402:
        return False
    body = error.body if isinstance(error.body, dict) else {}
    reason = (body.get("metadata") or {}).get("reason") if isinstance(body.get("metadata"), dict) else None
    return reason == IN_FLIGHT_REASON or IN_FLIGHT_REASON in str(error)


def is_retryable(error):
    return isinstance(error, RETRY_ERRORS) or is_in_flight_402(error)


def chat_with_retries(messages, log=print):
    """Like chat(), but when the call fails for a temporary reason, wait and try again
    (up to LLM_MAX_RETRIES times). One 429 "rate limited" error must not end a whole run.
    Any other 402 (really out of credits) is not retried: the caller turns it into a readable llm_error."""
    for attempt in range(config.LLM_MAX_RETRIES + 1):
        try:
            return chat(messages)
        except Exception as error:
            if not is_retryable(error) or attempt == config.LLM_MAX_RETRIES:
                raise  # out of retries: let the caller see the error
            wait = retry_wait(error, attempt)
            log(f"{type(error).__name__}, try {attempt + 1} of {config.LLM_MAX_RETRIES}: waiting {wait:.0f}s")
            time.sleep(wait)


def retry_wait(error, attempt):
    """Seconds to wait before the next try. If the server says how long (the Retry-After
    header on a 429), use that; otherwise wait 2, 4, 8... seconds (exponential backoff).
    An in-flight 402 waits longer: 10, 15, 20 seconds."""
    if is_in_flight_402(error):
        return IN_FLIGHT_WAITS[min(attempt, len(IN_FLIGHT_WAITS) - 1)]
    response = getattr(error, "response", None)
    retry_after = response.headers.get("retry-after") if response is not None else None
    try:
        return min(float(retry_after), 60)
    except (TypeError, ValueError):
        return 2 ** (attempt + 1)
