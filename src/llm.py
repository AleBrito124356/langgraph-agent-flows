"""Shared LLM factory for every flow in this repo.

All examples talk to NVIDIA NIM through its OpenAI-compatible endpoint, so
the single integration point is one `ChatOpenAI` instance. Swapping to any
other OpenAI-compatible provider (OpenRouter, Groq, a local vLLM server)
means changing two constants here and nothing else.

The factory fails fast with a readable message when NVIDIA_API_KEY is
missing, because "AuthenticationError: 401" is a terrible first impression
for someone cloning the repo.
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "meta/llama-3.3-70b-instruct"

_MISSING_KEY_MESSAGE = """\
NVIDIA_API_KEY is not set (or still holds the placeholder value).

Getting a free key takes about two minutes:

  1. Go to https://build.nvidia.com and sign up (no credit card required —
     new accounts include free API credits).
  2. Open any model page and click "Get API Key".
  3. Copy the key (it starts with "nvapi-").
  4. In this repo: copy .env.example to .env and paste the key into
     NVIDIA_API_KEY.

Then re-run this command.
"""


def get_llm(
    temperature: float = 0.2,
    model: str | None = None,
    streaming: bool = False,
) -> ChatOpenAI:
    """Return a ChatOpenAI client pointed at NVIDIA NIM.

    Args:
        temperature: Sampling temperature. Keep low (0.0-0.3) for routing and
            structured output, higher (0.4-0.8) for creative generation.
        model: Model id override. Falls back to the NIM_MODEL env var, then
            to DEFAULT_MODEL.
        streaming: Enable token streaming (used by flow 08).
    """
    load_dotenv()
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not api_key or "XXXX" in api_key:
        sys.stderr.write(_MISSING_KEY_MESSAGE)
        sys.exit(1)

    return ChatOpenAI(
        base_url=NIM_BASE_URL,
        api_key=api_key,
        model=model or os.getenv("NIM_MODEL", DEFAULT_MODEL),
        temperature=temperature,
        streaming=streaming,
    )
