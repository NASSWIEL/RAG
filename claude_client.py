"""Claude LLM client for the RAG pipeline, built on the official Anthropic SDK."""

import anthropic

_DEFAULT_MODEL = "claude-haiku-5-5"
_DEFAULT_EFFORT = "medium"
# Adaptive thinking is on for Haiku 5.5 and its tokens count against this cap.
_DEFAULT_MAX_TOKENS = 16000

# Module-level singleton so callers can reuse without re-initializing.
_state: dict = {"client": None}


class ClaudeRefusalError(RuntimeError):
    """Raised when Claude declines to answer (stop_reason == "refusal")."""


def initialize_llm() -> anthropic.Anthropic:
    """Create the Anthropic client and store it as the module singleton.

    Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.

    Returns:
        anthropic.Anthropic: The configured client.
    """
    client = anthropic.Anthropic()
    _state["client"] = client
    return client


def get_llm() -> anthropic.Anthropic:
    """Return the current Anthropic client, initializing it if not yet done.

    Returns:
        anthropic.Anthropic: The active client.
    """
    if _state["client"] is None:
        return initialize_llm()
    return _state["client"]


def generate_text(prompt: str, system: str | None = None) -> str:
    """Send a single prompt to Claude and return the text of its answer.

    Args:
        prompt: The user prompt.
        system: Optional system prompt.

    Returns:
        str: The concatenated text blocks of the response.

    Raises:
        ValueError: If prompt is empty.
        ClaudeRefusalError: If Claude declines the request.
    """
    if not prompt or not prompt.strip():
        raise ValueError("prompt must not be empty")

    response = get_llm().messages.create(
        model=_DEFAULT_MODEL,
        max_tokens=_DEFAULT_MAX_TOKENS,
        output_config={"effort": _DEFAULT_EFFORT},
        system=system if system else anthropic.omit,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        category = response.stop_details.category if response.stop_details else None
        raise ClaudeRefusalError(f"Claude declined the request (category: {category})")
    return "".join(block.text for block in response.content if block.type == "text")


def summarize(text: str, max_words: int = 150) -> str:
    """Summarize the given text to approximately the requested word count.

    Args:
        text: The text to summarize.
        max_words: Target word count for the summary.

    Returns:
        str: The summarized text.

    Raises:
        ValueError: If text is empty or whitespace-only.
    """
    if not text or not text.strip():
        raise ValueError("text must not be empty")

    prompt = (
        f"Summarize the following text in approximately {max_words} words. "
        "Be concise and preserve key facts:\n\n"
        f"{text}"
    )
    return generate_text(prompt)


def rerank_passages(query: str, passages: list[str]) -> list[str]:
    """Ask Claude to rerank retrieved passages by relevance to the query.

    Args:
        query: The user question.
        passages: List of text passages to rerank (order is input order).

    Returns:
        list[str]: Passages reordered from most to least relevant.
                   Falls back to the original order on parse failure.
    """
    if not passages:
        return []

    numbered = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(passages))
    prompt = (
        f"Query: {query}\n\n"
        f"Passages:\n{numbered}\n\n"
        "Return ONLY a comma-separated list of the passage numbers ordered from most "
        "to least relevant to the query (e.g. '3,1,2'). No explanation."
    )
    raw = generate_text(prompt).strip()
    try:
        indices = [int(x.strip()) - 1 for x in raw.split(",")]
        seen: set[int] = set()
        reranked: list[str] = []
        for idx in indices:
            if 0 <= idx < len(passages) and idx not in seen:
                reranked.append(passages[idx])
                seen.add(idx)
        for i, p in enumerate(passages):
            if i not in seen:
                reranked.append(p)
        return reranked
    except (ValueError, IndexError):
        return passages


def reset_llm() -> None:
    """Reset the module-level client singleton, forcing re-initialization on next use."""
    _state["client"] = None
