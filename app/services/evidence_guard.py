import re

from app.models import RetrievedChunk


def source_quality_warning(chunk: RetrievedChunk) -> str | None:
    markers = (
        "unknown" in chunk.section_number.casefold(),
        "fragment" in chunk.section_title.casefold(),
        "incomplete" in chunk.keywords,
    )
    return (
        "INCOMPLETE OR UNIDENTIFIED FRAGMENT: do not use as controlling authority."
        if any(markers)
        else None
    )


def coverage_gap_answer(
    question: str, chunks: list[RetrievedChunk]
) -> str | None:
    """Return a deterministic safe response for known controlling-evidence gaps.

    This guard prevents a model from combining adjacent statutes when the
    corpus lacks the provision needed to answer a high-risk entitlement query.
    """
    normalized = re.sub(r"\s+", " ", question.casefold())
    is_gratuity_entitlement = (
        "gratuity" in normalized
        and any(
            term in normalized
            for term in ("eligib", "calculat", "qualif", "how much", "amount")
        )
    )
    if not is_gratuity_entitlement:
        return None

    has_controlling_excerpt = any(
        "gratuity act" in chunk.act.casefold()
        and chunk.section_number.strip().casefold() == "4"
        for chunk in chunks
    )
    if has_controlling_excerpt:
        return None

    scoped_sources = [
        (index, chunk)
        for index, chunk in enumerate(chunks, start=1)
        if "gratuity act" in chunk.act.casefold()
        and "unknown" not in chunk.section_number.casefold()
    ]
    scope_text = ""
    if scoped_sources:
        descriptions = "; ".join(
            f"Section {chunk.section_number} concerns {chunk.section_title} [S{index}]"
            for index, chunk in scoped_sources
        )
        scope_text = f" The available excerpts are limited: {descriptions}."

    return (
        "I cannot determine gratuity eligibility or calculate the gratuity amount "
        "from the currently retrieved evidence."
        f"{scope_text} None of those excerpts contains the controlling eligibility "
        "conditions and calculation rule. Definitions from the Industrial Disputes "
        "Act cannot be substituted to create an entitlement under the Payment of "
        "Gratuity Act without an explicit legal connection in the retrieved text.\n\n"
        "**Next step:** Add and verify the complete gratuity eligibility and "
        "calculation provision in the corpus, re-index it, and ask the question again."
    )