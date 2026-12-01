# config.py
# Every setting for Zero Hallucinations lives in this one file.
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # the project folder (where this file is)

# ------------------------------------------------------------
# 1. Which LLM to use  (the ONE switch)
# ------------------------------------------------------------
# "groq", "gemini", "openrouter" or "local" (a small open model run by Ollama)
# Default: OpenRouter, using DeepSeek. See the "openrouter" entry below.
LLM_PROVIDER = "openrouter"

# All providers speak the same "OpenAI-compatible" API, so switching provider
# only changes the address (base_url), the model name and which key to use.
# "options" are extra settings sent with every request to that provider.
PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",              # or "openai/gpt-oss-120b" (smarter, slower)
        "key_name": "GROQ_API_KEY",
        "options": {"temperature": 0, "reasoning_effort": "low"},  # gpt-oss thinks first; "low" = think briefly
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.5-flash-lite",
        "key_name": "GEMINI_API_KEY",
        "options": {},                              # Gemini 3 ignores temperature, so we send none
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        # DeepSeek's stable chat model on OpenRouter. Other DeepSeek slugs:
        # "deepseek/deepseek-v4.1-flash" (cheaper, 1M context) or "deepseek/deepseek-v3.2".
        "model": "deepseek/deepseek-chat",
        "key_name": "OPENROUTER_API_KEY",
        "options": {"temperature": 0},
    },
    "local": {
        "base_url": "http://localhost:11434/v1",    # Ollama running on this machine
        "model": "qwen3:4b-instruct",
        "key_name": None,                           # no key needed
        "options": {"temperature": 0},
    },
}

LLM_TIMEOUT_SECONDS = 60     # give up on ONE LLM call after this many seconds
LLM_MAX_RETRIES = 3          # how many times to retry a failed call (429, timeout, ...)
MAX_OUTPUT_TOKENS = 800      # longest reply we accept (models that "think" first need room)
# (harness.py uses its own, larger MAX_REPLY_TOKENS: its replies carry code.)

# ------------------------------------------------------------
# 2. Documents and search
# ------------------------------------------------------------
# The clean corpus (built from data/saudi_admissions_raw/, which is never indexed).
# Override with the CORPUS_DIR environment variable.
import os
CORPUS_DIR = ROOT / os.environ.get("CORPUS_DIR", "data/saudi_admissions")

UNIVERSITIES_FILE = ROOT / "data" / "universities.csv"   # prefix,name_en,name_ar,aliases
SOURCES_FILE = ROOT / "data" / "sources.csv"             # file,university,url,notes
ADMISSION_RULES_FILE = ROOT / "data" / "admission_rules.csv"  # weights + minimums per university/track

# Multilingual (Arabic + English), 470 MB. It reads at most 128 tokens per chunk: rag.py warns about
# any chunk that is longer (the rest of it would not be searched).
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_CHUNK_TOKENS = 128

CHUNK_SIZE = 50              # words per chunk, INCLUDING the "<university> admission:" header
CHUNK_OVERLAP = 10           # words shared by two neighbouring chunks
TOP_K = 4                    # how many chunks one search returns
MIN_SCORE = 0.30             # if no chunk scores this high, answer "I don't know" (must be re-tuned)

# ------------------------------------------------------------
# 3. The agent
# ------------------------------------------------------------
MAX_STEPS = 5                # most LLM calls the agent may make for ONE question
AGENT_TIMEOUT_SECONDS = 120  # most time the agent may spend on ONE question
MAX_HISTORY_TURNS = 3        # earlier questions + answers the agent remembers in a conversation
VERBOSE = True               # print every step the agent takes
LOG_FILE = ROOT / "logs" / "agent_log.jsonl"   # one line per agent event

# ------------------------------------------------------------
# 4. Evaluation
# ------------------------------------------------------------
EVAL_FILE = ROOT / "eval" / "questions.json"
