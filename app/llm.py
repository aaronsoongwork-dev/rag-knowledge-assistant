"""Gemini: follow-up query rewriting and grounded answers with citations.

Retrieved chunks are numbered and sent inside <source id="n"> tags. Gemini is told to cite with
[n] after each claim; we parse those markers, drop any number that was not a retrieved source, and
renumber sources in order of first use. Unlike an API-level citation feature this is prompt-based:
the model can still attach a marker to the wrong passage, so measure it with the eval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from google import genai
from google.genai import errors, types

from app.config import Settings
from app.conversation import Turn
from app.models import Chunk, LLMUnavailableError, ProviderError

ANSWER_SYSTEM_PROMPT = """\
You are the company's internal knowledge assistant. Employees ask you about HR policies, the \
employee handbook, technical documentation, internal SOPs, product specifications and company \
guidelines.

Answer using only the information in the sources provided. Each source is an excerpt from an \
internal file; its title gives the file name and the page or section.

- Ground every factual statement in the sources. Right after each sentence or claim, cite the \
source ids it comes from in square brackets, for example [2] or [1][3]. Use only ids that appear \
in the sources. Do not add a list of sources or footnotes at the end.
- If the sources do not contain the answer, say plainly that you could not find it in the \
knowledge base, and mention any closely related information you did find. Never fill gaps with \
general knowledge or guesses, and never invent policy details, numbers or names.
- If two sources disagree, point out the conflict and cite both.
- Lead with the direct answer, then the details that matter. Use short bullet lists for steps or \
several items. Plain Markdown only: bold and bullet lists, no headings or tables.
- The conversation history is there only to understand what the user refers to; facts must come \
from the sources."""

REWRITE_SYSTEM_PROMPT = """\
You turn a user's latest message in a conversation into a standalone search query for an internal \
document search engine. Resolve pronouns and references ("it", "that policy", "what about \
contractors?") using the conversation, and keep every name, product, number and topic that matters. \
Output only the rewritten question on a single line, with no preamble or quotes. If the latest \
message is already standalone, output it unchanged."""

# One or more citation markers: "[2]", "[1, 3]", with optional whitespace before them.
_CITATION_RE = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")

_REFUSAL_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "MODEL_ARMOR"}


@dataclass
class Source:
    number: int
    chunk: Chunk
    quotes: list[str] = field(default_factory=list)  # stays empty: Gemini returns no quoted spans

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
    stop_reason: str | None  # "end_turn" | "max_tokens" | "refusal" | None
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


def build_sources_block(chunks: Sequence[Chunk]) -> str:
    parts = ["<sources>"]
    for number, chunk in enumerate(chunks, start=1):
        title = f"{chunk.filename} ({chunk.location})".replace('"', "'")
        parts.append(f'<source id="{number}" title="{title}">\n{chunk.text}\n</source>')
    parts.append("</sources>")
    return "\n".join(parts)


def parse_citations(text: str, chunks: Sequence[Chunk]) -> tuple[list[dict], list[Source]]:
    """Split answer text at [n] markers into segments and numbered sources.

    A marker is only treated as a citation if every number in it is a real source id; anything else
    (for example "[2026]") is left in the text untouched.
    """
    segments: list[dict] = []
    sources: list[Source] = []
    number_for_index: dict[int, int] = {}
    pos = 0
    for match in _CITATION_RE.finditer(text):
        ids = [int(x) for x in match.group(1).split(",")]
        if not all(1 <= i <= len(chunks) for i in ids):
            continue
        cited: list[int] = []
        for i in ids:
            index = i - 1
            if index not in number_for_index:
                number_for_index[index] = len(sources) + 1
                sources.append(Source(number=number_for_index[index], chunk=chunks[index]))
            if number_for_index[index] not in cited:
                cited.append(number_for_index[index])
        before = text[pos:match.start()]
        if before or not segments:
            segments.append({"text": before, "citations": cited})
        else:  # markers back to back, e.g. "[1] [2]": attach to the previous segment
            segments[-1]["citations"] += [n for n in cited if n not in segments[-1]["citations"]]
        pos = match.end()
    if pos < len(text):
        segments.append({"text": text[pos:], "citations": []})
    return segments, sources


def response_text(response: Any) -> str:
    """Join the answer's text parts, skipping thought parts."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates or candidates[0].content is None:
        return ""
    parts = candidates[0].content.parts or []
    return "".join(p.text for p in parts if p.text and not getattr(p, "thought", False))


def _finish_reason(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None) or []
    reason = candidates[0].finish_reason if candidates else None
    return getattr(reason, "name", None) or (str(reason) if reason else None)


def _block_reason(response: Any) -> str | None:
    feedback = getattr(response, "prompt_feedback", None)
    reason = getattr(feedback, "block_reason", None) if feedback else None
    return getattr(reason, "name", None) or (str(reason) if reason else None)


def parse_answer(response: Any, chunks: Sequence[Chunk]) -> Answer:
    text = response_text(response).strip()
    segments, sources = parse_citations(text, chunks)
    plain = "".join(s["text"] for s in segments).strip()
    marked = "".join(s["text"] + "".join(f"[{n}]" for n in s["citations"]) for s in segments).strip()

    finish = _finish_reason(response)
    blocked = _block_reason(response)
    notice = None
    stop_reason = "end_turn"
    if blocked or finish in _REFUSAL_REASONS:
        stop_reason = "refusal"
        notice = f"The model declined to answer this request ({blocked or finish})."
        if not plain:
            plain = marked = "I can't help with that request."
            segments = [{"text": plain, "citations": []}]
    elif finish == "MAX_TOKENS":
        stop_reason = "max_tokens"
        notice = "The answer was cut off because it reached the maximum length."

    meta = getattr(response, "usage_metadata", None)
    usage = {}
    for ours, theirs in (("input_tokens", "prompt_token_count"), ("output_tokens", "candidates_token_count")):
        value = getattr(meta, theirs, None) if meta else None
        if isinstance(value, int):
            usage[ours] = value

    return Answer(text=marked, plain_text=plain, segments=segments, sources=sources, stop_reason=stop_reason,
                  model=getattr(response, "model_version", None), usage=usage, notice=notice)


NO_CONTEXT_ANSWER = (
    "I couldn't find anything about that in the knowledge base. Try rephrasing the question, or upload "
    "the document that covers it."
)


class GeminiLLM:
    def __init__(self, settings: Settings, client: Any = None):
        self.settings = settings
        self._client = client

    @property
    def client(self):
        if self._client is None:
            try:
                self._client = genai.Client(api_key=self.settings.gemini_api_key)
            except ValueError as exc:  # raised when no API key is configured
                raise LLMUnavailableError(
                    "No Gemini API key found. Set GEMINI_API_KEY in .env, then restart."
                ) from exc
        return self._client

    def _generate(self, *, system: str, prompt: str, max_tokens: int):
        try:
            return self.client.models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens),
            )
        except errors.ClientError as exc:
            message = exc.message or str(exc)
            if exc.code in (401, 403) or "api key" in message.lower():
                raise LLMUnavailableError(f"Gemini rejected the API key ({exc.code}): {message}") from exc
            if exc.code == 429:
                raise ProviderError("Gemini API rate limit or quota reached; try again shortly.") from exc
            raise ProviderError(f"Gemini API error ({exc.code}): {message}") from exc
        except errors.APIError as exc:
            raise ProviderError(f"Gemini API error ({exc.code}): {exc.message or exc}") from exc
        except LLMUnavailableError:
            raise
        except Exception as exc:  # network failures surface as HTTP-client exceptions
            raise ProviderError(f"Could not reach the Gemini API: {exc}") from exc

    def rewrite_query(self, history: Sequence[Turn], question: str) -> str:
        """Condense a follow-up question plus history into a standalone retrieval query."""
        if not history:
            return question
        response = self._generate(
            system=REWRITE_SYSTEM_PROMPT,
            prompt=f"<conversation>\n{format_history(history)}\n</conversation>\n\n"
                   f"<latest_message>\n{question}\n</latest_message>",
            max_tokens=4000,
        )
        if _block_reason(response) or _finish_reason(response) in _REFUSAL_REASONS:
            return question
        lines = [line.strip().strip('"').strip() for line in response_text(response).splitlines() if line.strip()]
        rewritten = lines[0] if lines else ""
        return rewritten if 0 < len(rewritten) <= 500 else question

    def answer(self, question: str, history: Sequence[Turn], chunks: Sequence[Chunk]) -> Answer:
        if not chunks:
            return Answer(text=NO_CONTEXT_ANSWER, plain_text=NO_CONTEXT_ANSWER,
                          segments=[{"text": NO_CONTEXT_ANSWER, "citations": []}], sources=[],
                          stop_reason=None, model=None)
        prompt = build_sources_block(chunks) + "\n\n"
        if history:
            prompt += f"<conversation_history>\n{format_history(history)}\n</conversation_history>\n\n"
        prompt += f"Question: {question}"
        response = self._generate(system=ANSWER_SYSTEM_PROMPT, prompt=prompt,
                                  max_tokens=self.settings.answer_max_tokens)
        return parse_answer(response, chunks)
