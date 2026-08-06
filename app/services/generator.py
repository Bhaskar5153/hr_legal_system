from google import genai
from google.genai import types

from app.config import Settings
from app.models import RetrievedChunk
from app.services.evidence_guard import coverage_gap_answer, source_quality_warning


SYSTEM_INSTRUCTION = """You are LegalHR, a careful Indian labour-law information assistant.
Answer only from the supplied legal excerpts. Cite every material legal claim with one or
more source labels such as [S1]. Never invent a section, deadline, entitlement, authority,
or citation.

STRICT CROSS-ACT RULE:
- Never use a definition, eligibility test, formula, remedy, deadline, or entitlement from
  one Act to establish a right under a different Act.
- You may connect two Acts only when a supplied excerpt explicitly cross-references or
  incorporates the other Act. Cite the excerpt that establishes that connection.
- Topical similarity is not legal authority. A related provision from another Act is not
  a substitute for the controlling provision.
- If the controlling Act or provision is missing, explicitly say the retrieved evidence is
  insufficient. Do not assemble a plausible answer from adjacent statutes.
- Treat excerpts marked incomplete or unidentified as non-controlling context.

Distinguish eligibility, calculation, procedure, definitions, and enforcement; do not answer
one using evidence that only covers another. If the excerpts are insufficient, say what is
missing and recommend consulting a qualified Indian labour-law professional. Distinguish
central law from state-specific rules and ask for the state where relevant. Mention that laws
and amendments should be verified for the applicable date. Do not claim to provide legal
advice. Be concise, practical, and use plain language."""


def response_shape_instruction(question: str) -> str:
    normalized = " ".join(question.casefold().split())
    section_lookup = (
        "section" in normalized
        and any(
            normalized.startswith(prefix)
            for prefix in ("what", "which", "tell me", "give me")
        )
    )
    if section_lookup:
        return """This is a short section-lookup question:
- Answer in no more than three sentences.
- Give the section number and title first if the retrieved evidence establishes it.
- If the request could mean definition, prohibition, complaint, or inquiry, state that
  ambiguity briefly and ask one clarifying question.
- If the requested provision is absent, say so directly. Do not enumerate every related
  section and do not provide a general survey of the Act."""
    return (
        "Match the response length and detail to the question. Lead with the direct "
        "answer; add detail only when it helps resolve the question."
    )


class GeminiGenerator:
    def __init__(self, settings: Settings):
        settings.require_gcp()
        self.settings = settings
        self.client = genai.Client(
            vertexai=True,
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
            http_options=types.HttpOptions(api_version="v1"),
        )

    def generate(
        self, question: str, chunks: list[RetrievedChunk], history: list[dict]
    ) -> str:
        guarded_answer = coverage_gap_answer(question, chunks)
        if guarded_answer:
            return guarded_answer

        context_blocks = []
        used = 0
        for index, chunk in enumerate(chunks, start=1):
            warning = source_quality_warning(chunk)
            block = (
                f"[S{index}] Act: {chunk.act}; Section: {chunk.section_number}; "
                f"Title: {chunk.section_title}\n"
                f"{f'SOURCE QUALITY WARNING: {warning}\\n' if warning else ''}"
                f"{chunk.text}"
            )
            if used + len(block) > self.settings.max_context_chars:
                break
            context_blocks.append(block)
            used += len(block)
        history_text = "\n".join(
            f"{item.get('role', 'user')}: {str(item.get('content', ''))[:1000]}"
            for item in history[-6:]
        )
        prompt = f"""Conversation context (may be incomplete):
{history_text or "(none)"}

Retrieved legal excerpts:
{chr(10).join(context_blocks) or "(no relevant excerpts found)"}

User question: {question}

Response-shape requirement:
{response_shape_instruction(question)}

Write a grounded answer with inline [S#] citations. End with a short "Next step" when
the question requires facts not supplied by the user. Before answering, perform this
silent check: identify the right/obligation asked about, identify its controlling Act in
the excerpts, and verify that the cited excerpt actually states that rule. If any check
fails, provide an insufficient-evidence response instead."""
        response = self.client.models.generate_content(
            model=self.settings.generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.9,
                max_output_tokens=2048,
            ),
        )
        if not response.text:
            raise RuntimeError("Gemini returned an empty response")
        return response.text