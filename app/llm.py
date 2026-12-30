"""Claude: follow-up query rewriting and grounded answers with native citations.

Each retrieved chunk is sent as its own `document` content block with `citations: {enabled: true}`.
Claude then returns text blocks whose `citations` point at a `document_index`, which we map back
to the chunk (file, page/heading) - the citation is produced by the API, not parsed out of the
model's free text, so it always refers to a real retrieved passage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import anthropic

from app.config import Settings
from app.conversation import Turn
from app.models import Chunk, LLMUnavailableError, ProviderError

FALLBACK_BETA = "server-side-fallback-2026-07-01"

ANSWER_SYSTEM_PROMPT = """\
You are the company's internal knowledge assistant. Employees ask you about HR policies, the \
employee handbook, technical documentation, internal SOPs, product specifications and company \
guidelines.

Answer using only the information in the provided documents. Each document is an excerpt from an \
internal file; its title gives the file name and the page or section.

- Ground every factual statement in the documents. Citations are attached automatically, so do not \
write bracketed references, footnotes or a list of sources yourself.
- If the documents do not contain the answer, say plainly that you could not find it in the \
knowledge base, and mention any closely related information you did find. Never fill gaps with \
general knowledge or guesses, and never invent policy details, numbers or names.
- If two documents disagree, point out the conflict and cite both.
- Lead with the direct answer, then the details that matter. Use short bullet lists for steps or \
several items. Plain Markdown only: bold and bullet lists, no headings or tables.
- The conversation history is there only to understand what the user refers to; facts must come \
from the documents."""

REWRITE_SYSTEM_PROMPT = """\
You turn a user's latest message in a conversation into a standalone search query for an internal \
document search engine. Resolve pronouns and references ("it", "that policy", "what about \
contractors?") using the conversation, and keep every name, product, number and topic that matters. \
Output only the rewritten question on a single line, with no preamble or quotes. If the latest \
message is already standalone, output it unchanged."""


@dataclass
class Source:
    number: int
    chunk: Chunk
    quotes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "number": self.number,
            "chunk_id": self.chunk.id,
            "doc_id": self.chunk.doc_id,
            "filename": self.chunk.filename,
            "location": self.chunk.location,
            "page": self.chunk.page,
            "heading": self.chunk.heading,
            "quotes": self.quotes,
            "text": self.chunk.text,
        }


@dataclass
class Answer:
    text: str  # answer with [n] markers after cited passages
    plain_text: str  # answer without markers (stored in conversation history)
    segments: list[dict]
    sources: list[Source]
    stop_reason: str | None
    model: str | None
    usage: dict[str, int] = field(default_factory=dict)
    notice: str | None = None

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "segments": self.segments,
            "sources": [s.to_dict() for s in self.sources],
            "stop_reason": self.stop_reason,
            "model": self.model,
            "usage": self.usage,
            "notice": self.notice,
        }


def format_history(history: Sequence[Turn]) -> str:
    lines = []
    for turn in history:
        lines.append(f"User: {turn.question}")
        lines.append(f"Assistant: {turn.answer}")
    return "\n".join(lines)


def build_document_blocks(chunks: Sequence[Chunk]) -> list[dict]:
    return [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": chunk.text},
            "title": f"{chunk.filename} ({chunk.location})",
            "citations": {"enabled": True},
        }
        for chunk in chunks
    ]


def parse_answer(message: Any, chunks: Sequence[Chunk]) -> Answer:
    """Turn a Messages API response into answer text, segments and numbered sources."""
    segments: list[dict] = []
    sources: list[Source] = []
    number_for_index: dict[int, int] = {}
    notice = None

    for block in message.content:
        block_type = getattr(block, "type", None)
        if block_type == "fallback":
            notice = "Answered by a fallback model after the primary model declined."
            continue
        if block_type != "text":
            continue  # thinking blocks etc.
        cited: list[int] = []
        for citation in getattr(block, "citations", None) or []:
            index = getattr(citation, "document_index", None)
            if index is None or not 0 <= index < len(chunks):
                continue
            if index not in number_for_index:
                number_for_index[index] = len(sources) + 1
                sources.append(Source(number=number_for_index[index], chunk=chunks[index]))
            number = number_for_index[index]
            quote = (getattr(citation, "cited_text", "") or "").strip()
            source = sources[number - 1]
            if quote and quote not in source.quotes:
                source.quotes.append(quote)
            if number not in cited:
                cited.append(number)
        segments.append({"text": block.text, "citations": cited})

    plain = "".join(s["text"] for s in segments).strip()
    marked = "".join(s["text"] + "".join(f"[{n}]" for n in s["citations"]) for s in segments).strip()
    stop_reason = getattr(message, "stop_reason", None)

    if stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        notice = "The model declined to answer this request" + (f" (category: {category})." if category else ".")
        if not plain:
            plain = marked = "I can't help with that request."
            segments = [{"text": plain, "citations": []}]
    elif stop_reason == "max_tokens":
        notice = "The answer was cut off because it reached the maximum length."

    usage_obj = getattr(message, "usage", None)
    usage = {}
    for key in ("input_tokens", "output_tokens"):
        value = getattr(usage_obj, key, None)
        if isinstance(value, int):
            usage[key] = value

    return Answer(text=marked, plain_text=plain, segments=segments, sources=sources, stop_reason=stop_reason,
                  model=getattr(message, "model", None), usage=usage, notice=notice)


NO_CONTEXT_ANSWER = (
    "I couldn't find anything about that in the knowledge base. Try rephrasing the question, or upload "
    "the document that covers it."
)


class ClaudeLLM:
    def __init__(self, settings: Settings, client: Any = None):
        self.settings = settings
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = anthropic.Anthropic()
        return self._client

    def _create(self, **kwargs):
        params = {"model": self.settings.anthropic_model, **kwargs}
        if self.settings.use_refusal_fallbacks:
            # On a safety decline the API re-runs the request on a fallback model inside the same call.
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        try:
            return self.client.beta.messages.create(**params)
        except anthropic.AuthenticationError as exc:
            raise LLMUnavailableError("Claude rejected the credentials (401). Check ANTHROPIC_API_KEY.") from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMUnavailableError(f"Claude API permission denied: {exc.message}") from exc
        except anthropic.RateLimitError as exc:
            raise ProviderError("Claude API rate limit reached; try again shortly.") from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"Claude API error ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError("Could not reach the Claude API (network error).") from exc
        except TypeError as exc:
            if "authentication" in str(exc).lower():
                raise LLMUnavailableError(
                    "No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY, then restart."
                ) from exc
            raise

    def rewrite_query(self, history: Sequence[Turn], question: str) -> str:
        """Condense a follow-up question plus history into a standalone retrieval query."""
        if not history:
            return question
        message = self._create(
            max_tokens=4000,
            output_config={"effort": self.settings.rewrite_effort},
            system=REWRITE_SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"<conversation>\n{format_history(history)}\n</conversation>\n\n"
                           f"<latest_message>\n{question}\n</latest_message>",
            }],
        )
        if getattr(message, "stop_reason", None) == "refusal":
            return question
        text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text").strip()
        lines = [line.strip().strip('"').strip() for line in text.splitlines() if line.strip()]
        rewritten = lines[0] if lines else ""
        return rewritten if 0 < len(rewritten) <= 500 else question

    def answer(self, question: str, history: Sequence[Turn], chunks: Sequence[Chunk]) -> Answer:
        if not chunks:
            return Answer(text=NO_CONTEXT_ANSWER, plain_text=NO_CONTEXT_ANSWER,
                          segments=[{"text": NO_CONTEXT_ANSWER, "citations": []}], sources=[],
                          stop_reason=None, model=None)
        prompt = ""
        if history:
            prompt += f"<conversation_history>\n{format_history(history)}\n</conversation_history>\n\n"
        prompt += f"Question: {question}"
        message = self._create(
            max_tokens=self.settings.answer_max_tokens,
            output_config={"effort": self.settings.answer_effort},
            system=ANSWER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": [*build_document_blocks(chunks), {"type": "text", "text": prompt}]}],
        )
        return parse_answer(message, chunks)
