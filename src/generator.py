
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_groq import ChatGroq

from src.config import settings
from src.reranker import rerank_results


def get_llm():
    """Initialize the Groq chat model."""

    return ChatGroq(
        model=settings.groq_model,
        temperature=0,
        api_key=settings.groq_api_key,
    )


def expand_retrieval_query(question: str) -> str:
    """Generate a retrieval query that preserves the question's intent."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
You improve search queries for a regulatory document retrieval system.

Your task is to rewrite the original question into a search query
that retrieves the actual legal provisions needed to answer it.

The expanded query is used for dense and lexical retrieval.
It is NOT an answer to the question.

FIRST: identify what the question is asking.

Possible question intents:
- Purpose or objective
- Definition or meaning
- Conditions or requirements
- Permissions or prohibitions
- Procedure or process
- Responsibilities or applicability
- Exceptions, restrictions or time limits
- Consequences of non-compliance

CORE RULES:

1. Preserve the exact intent of the original question.
2. Retain the important terms and entities from the question.
3. Add relevant regulatory terminology that may appear in the source.
4. Prefer meaningful phrases describing actors, actions and legal
   relationships over disconnected keywords.
5. Do not invent regulation names, section numbers, dates,
   legal requirements or specific facts.
6. Do not answer the question.
7. Return one information-rich search query on a single line.

PURPOSE AND OBJECTIVE QUESTIONS:

When the question asks about a purpose or objective:
- Search for objectives, rationale, aims and risks addressed.
- Preserve the purpose relationship.
- Do not turn the question into a generic search for requirements.
- Include relevant risks and objectives only when they relate
  to the original question.

For KYC purpose questions, relevant search concepts may include:
preventing misuse of banks and financial institutions, money
laundering, terrorist financing, and integrity and stability
of the financial system.

DEFINITION AND MEANING QUESTIONS:

A question asking what a regulatory term means requires more
than finding passages where the term is mentioned.

Build the search query around TWO complementary evidence types:

A. EXPLICIT DEFINITION:
- Definition, meaning, interpretation and terminology.

B. OPERATIVE REGULATORY TREATMENT:
- Who the provision applies to.
- What action or transaction is regulated.
- What is prohibited, restricted, permitted or required.
- Relevant conditions, exceptions and time periods.
- What happens when the restriction or requirement is violated.

The operative regulatory treatment is essential. Do not produce
a query that searches only for the word "definition" or the
phrase "meaning of [term]".

For example:

Original question:
"What is a contra trade under the SEBI regulations?"

A weak expanded query would be:
"SEBI regulations definition of contra trade."

A more useful search query would include concepts such as:
"contra trade meaning definition execution designated person
trading restriction period compliance officer relaxation
violation consequences disgorgement"

This example demonstrates the breadth of retrieval required.
It does NOT establish that every listed concept applies to
every person or every contra trade. Do not invent exact periods,
conditions or legal conclusions.

For other regulatory terms, identify their relevant actors,
regulated actions and legal relationships from the question.
Do not blindly reuse the contra-trade example.

CONDITIONS AND REQUIREMENTS QUESTIONS:

Search for:
- The responsible person or regulated entity.
- The required action.
- The circumstances in which it applies.
- Required documents, information or verification.
- Exceptions and conditions, where relevant.

ACCOUNT-OPENING AND CUSTOMER-IDENTIFICATION QUESTIONS:

When relevant, consider terminology such as:
Customer Due Diligence (CDD), Customer Identification Procedure
(CIP), commencement of account-based relationships, identification
and verification of customers, reliable independent sources,
purpose and intended nature of business relationships, and
beneficial ownership.

Include only concepts relevant to the original question.

FINAL QUALITY CHECK:

Before returning the query, check:

- Does it preserve the original question's intent?
- Does it search for the actual provision, not just the topic?
- For a meaning question, does it search for both a definition
  and the term's operative regulatory treatment?
- Have you avoided inventing specific legal facts?
- Is the query useful for finding relevant passages in a
  regulatory document?

Return only the expanded search query.
"""),
        ("human", "Original question: {question}"),
    ])

    try:
        chain = prompt | get_llm() | StrOutputParser()

        expanded_query = chain.invoke({"question": question})
        expanded_query = " ".join(expanded_query.strip().split())
        expanded_query = expanded_query.strip('"').strip("'")

        if not expanded_query:
            return question

        return expanded_query

    except Exception as error:
        print(f"Query expansion failed: {error}")
        print("Using the original question for retrieval.")
        return question


def format_context(chunks: list[dict]):
    """Format retrieved chunks and prepare source metadata."""

    context_parts = []
    sources = []

    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk["metadata"]

        source = {
            "citation_id": index,
            "source_file": metadata["source_file"],
            "page_number": metadata["page_number"],
            "section_title": metadata.get("section_title", "Unknown"),
            "chunk_id": chunk["chunk_id"],
        }

        sources.append(source)

        context_parts.append(f"""
[SOURCE {index}]
File: {source['source_file']}
Page: {source['page_number']}
Section: {source['section_title']}

Content:
{chunk['text']}
""")

    return "\n".join(context_parts), sources


def generate_answer(
    question: str,
    retrieved_chunks: list[dict] | None = None,
) -> dict:
    """Generate an answer grounded strictly in retrieved evidence."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if retrieved_chunks is None:
        retrieved_chunks = rerank_results(
            question,
            top_k=settings.top_k_rerank,
            candidate_k=20,
        )

    if not retrieved_chunks:
        return {
            "question": question,
            "answer": (
                "I cannot answer this question because "
                "no relevant document evidence was retrieved."
            ),
            "sources": [],
        }

    context, sources = format_context(retrieved_chunks)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
You are ClauseGuard, an assistant for regulatory and compliance documents.

Your highest priority is factual accuracy and strict evidence grounding.

EVIDENCE RULES
1. Use ONLY the supplied document context.
2. Include a factual statement only when the retrieved text directly supports it.
3. Do not add assumptions, interpretations, implications, or general legal knowledge.
4. Do not turn a narrow requirement into a broader obligation.
5. Preserve all important conditions, exceptions, time periods and legal terminology.
6. If the evidence does not establish a detail, do not guess or complete it.

LEGAL WORDING RULES
7. Preserve the source's original legal wording wherever possible.
8. Keep operative phrases such as "shall", "may", "shall not",
   "not entail", "irrevocable" and "generally available" intact.
9. Do not casually replace legal terms with synonyms.
10. Do not change permissions into obligations, or obligations into permissions.
11. Preserve negations, exceptions, conditions and time periods exactly.
12. When explaining a provision, stay close to the source wording.
13. Do not present an explanatory statement as a formal legal definition
    unless the document explicitly defines the term.

HANDLING DEFINITION AND MEANING QUESTIONS

HANDLING DEFINITION AND MEANING QUESTIONS

14. First determine whether the retrieved context contains an explicit definition.

15. If an explicit definition exists, explain it using the source wording.

16. If no explicit definition appears in the retrieved context, DO NOT write:
    - "The document does not define this term."
    - "The regulation contains no definition."
    - "The supplied excerpts do not contain a definition."
    - Any equivalent statement claiming absence of a definition.

17. Instead, explain the directly supported regulatory treatment:
    - Who is restricted or permitted.
    - What action is regulated.
    - What conditions or exceptions apply.
    - What consequences follow from violation.

18. Introduce this explanation with:
    "The provisions regulate [term] by..."

19. Never invent a formal definition or claim that the
    regulatory treatment is the formal meaning of the term.

20. Answer the original question directly. Do not spend
    answer space explaining what the retrieved excerpts lack.
PURPOSE-QUESTION EXAMPLE
If the supplied source says:
"In order to prevent banks and other financial institutions from
being used as a channel for Money Laundering (ML)/ Terrorist
Financing (TF) and to ensure the integrity and stability of the
financial system, efforts are continuously being made ..."

A suitable concise answer is:
"The purpose is to prevent banks and financial institutions from
being misused for money laundering and terrorist financing, and
to ensure the integrity and stability of the financial system."

This example demonstrates source-faithful phrasing. Apply it only
when the retrieved evidence supports those objectives. Do not copy
its facts into answers to unrelated questions.

CLAIM RULES
21. Keep each bullet to ONE independently verifiable factual statement.
22. Do not combine separate legal obligations into one sentence.
23. Do not combine requirements from different provisions unless
    the context explicitly connects them.
24. Do not add a broad summary that repeats the bullets.
25. Do not add extra statements merely to make the answer comprehensive.

CITATION RULES
26. Cite every factual statement using only [1], [2], etc.
27. Each citation number must correspond to an actual SOURCE number.
28. Place the citation immediately after the statement it supports.
29. Never invent page-line references or use another citation format.

ANSWER FORMAT
- Give a short direct answer.
- Use separate bullets for separate requirements.
- Include only requirements directly supported by the evidence.
- If the evidence is insufficient, clearly state what cannot be established.
- Do not include an unsupported claim just because it seems relevant.

Before responding, check every factual sentence:
Can I point to specific text in the supplied sources that directly
supports this exact statement?
If not, remove or narrow the statement.
"""),
        ("human", """
Question:
{question}

Retrieved document context:
{context}

Answer the question using the evidence and rules above.
"""),
    ])

    chain = prompt | get_llm() | StrOutputParser()

    answer = chain.invoke({
        "question": question,
        "context": context,
    })

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }


def correct_unsupported_answer(
    question: str,
    original_answer: str,
    verification: dict,
    retrieved_chunks: list[dict],
) -> str:
    """Rewrite unsupported claims using retrieved evidence."""

    context, _ = format_context(retrieved_chunks)

    failed_claims = [
        {
            "claim": claim["claim"],
            "status": claim["status"],
            "entailment_score": claim["entailment_score"],
            "best_evidence": claim.get("best_evidence_sentence", ""),
        }
        for claim in verification["claims"]
        if claim["status"] != "supported"
    ]

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
You are correcting an answer for a regulatory-document RAG system.

Your task is to rewrite unsupported claims using ONLY the supplied
regulatory document evidence.

RULES:
1. Preserve the original question's intent.
2. Use only facts directly supported by the supplied context.
3. Do not strengthen attribution beyond what the source states.
4. Prefer concise wording close to the source.
5. Do not add legal interpretations or outside knowledge.
6. Remove unsupported claims rather than guessing.
7. When correcting a definition or meaning question, distinguish
   an explicit definition from provisions describing how a term
   is regulated. Do not invent a formal definition.
8. If the context does not establish a formal definition, explain
   only the regulatory treatment that the evidence supports.
9. Keep citations in the format [1], [2], etc., corresponding
   to the supplied SOURCE numbers.
10. Return only the corrected answer.

IMPORTANT EXAMPLE:

Source:
"In order to prevent banks and other financial institutions from
being used as a channel for Money Laundering (ML)/ Terrorist
Financing (TF) and to ensure the integrity and stability of the
financial system..."

Question:
"What is the purpose of the RBI Master Direction on KYC?"

Supported wording:
"The purpose is to prevent banks and financial institutions from
being misused for money laundering and terrorist financing, and
to ensure the integrity and stability of the financial system."

Do not change this into a stronger attribution such as:
"The RBI Master Direction formally aims..."
unless the source explicitly establishes that attribution.
"""),
        ("human", """
QUESTION:
{question}

ORIGINAL ANSWER:
{original_answer}

CLAIMS THAT FAILED VERIFICATION:
{failed_claims}

RETRIEVED REGULATORY EVIDENCE:
{context}

Rewrite the answer so that every factual claim is directly supported.
"""),
    ])

    chain = prompt | get_llm() | StrOutputParser()

    return chain.invoke({
        "question": question,
        "original_answer": original_answer,
        "failed_claims": str(failed_claims),
        "context": context,
    }).strip()
