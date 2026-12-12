
import re

from src.retriever import get_chroma_collection


def get_chunk_order(chunk_id: str) -> tuple[int, int]:
    """Extract page number and chunk index from a chunk ID."""

    match = re.search(r"_(\d+)_(\d+)$", chunk_id)

    if not match:
        raise ValueError(
            f"Unexpected chunk ID format: {chunk_id}"
        )

    return int(match.group(1)), int(match.group(2))


def resolve_regulatory_clause_contexts() -> dict:
    """
    Associate Roman-numbered subclauses with their governing
    numbered parent clauses across page and chunk boundaries.

    Example:
        (2) Such trading plan shall:
            ...
            (vi) not entail trading in securities for market abuse.

    The returned context retains the parent and subclause
    source references separately.
    """

    collection = get_chroma_collection()

    stored = collection.get(
        include=["documents", "metadatas"]
    )

    chunks = []

    for index, chunk_id in enumerate(stored["ids"]):
        metadata = stored["metadatas"][index]

        chunks.append({
            "chunk_id": chunk_id,
            "text": stored["documents"][index],
            "metadata": metadata,
        })

    chunks.sort(
        key=lambda chunk: (
            chunk["metadata"]["source_file"],
            int(chunk["metadata"]["page_number"]),
            get_chunk_order(chunk["chunk_id"])[1],
        )
    )

    contexts = {}
    active_parents = {}

    parent_pattern = re.compile(
        r"^\s*\((\d+)\)\s*(.+?)\s*$"
    )

    subclause_pattern = re.compile(
        r"^\s*\(([ivxlcdm]+)\)\s*(.+?)\s*$",
        re.IGNORECASE,
    )

    for chunk in chunks:
        source_file = chunk["metadata"]["source_file"]
        active_parent = active_parents.get(source_file)

        for line in chunk["text"].splitlines():
            line = line.strip()

            if not line:
                continue

            parent_match = parent_pattern.match(line)

            if parent_match:
                parent_number = parent_match.group(1)
                parent_text = parent_match.group(2).strip()

                active_parent = {
                    "text": f"({parent_number}) {parent_text}",
                    "chunk_id": chunk["chunk_id"],
                    "source_file": source_file,
                    "page_number": chunk["metadata"]["page_number"],
                }

                active_parents[source_file] = active_parent
                continue

            subclause_match = subclause_pattern.match(line)

            if subclause_match and active_parent:
                marker = subclause_match.group(1).lower()
                subclause_text = line

                contexts[
                    (chunk["chunk_id"], marker)
                ] = {
                    "parent_text": active_parent["text"],
                    "parent_chunk_id": active_parent["chunk_id"],
                    "parent_source_file": active_parent["source_file"],
                    "parent_page_number": active_parent["page_number"],
                    "subclause_text": subclause_text,
                    "subclause_chunk_id": chunk["chunk_id"],
                    "subclause_source_file": source_file,
                    "subclause_page_number": chunk["metadata"]["page_number"],
                }

    return contexts
