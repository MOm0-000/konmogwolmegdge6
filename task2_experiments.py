"""Task 2: measured chunking, prompt constraints, and retrieval-k comparisons."""
import json
from RAG import (
    NETWORK, COMPARE_QUESTION, BASE_TEMPLATE, load_models, load_documents,
    build_index, make_chain, ask_question,
)

JSON_TEMPLATE = BASE_TEMPLATE.replace(
    "Helpful Answer:",
    'Format your answer in JSON with the key "answer". Output only JSON.\nHelpful Answer:'
)
CITATION_TEMPLATE = BASE_TEMPLATE.replace(
    "Helpful Answer:",
    'Format your answer in JSON with keys "answer" and "sources". '
    'Include at least 2 source references using exact filenames from the context. '
    'Output only JSON.\nHelpful Answer:'
)


def inspect_json(answer, source_docs, require_sources=False):
    try:
        obj = json.loads(answer.strip())
    except (ValueError, TypeError):
        print("Valid JSON: False")
        return
    print("Valid JSON: True")
    print("Has answer field:", isinstance(obj, dict) and "answer" in obj)
    if require_sources:
        allowed = {doc.metadata["filename"] for doc in source_docs}
        refs = obj.get("sources", []) if isinstance(obj, dict) else []
        refs = {r for r in refs if isinstance(r, str)} if isinstance(refs, list) else set()
        print("At least two distinct retrieved source filenames:", len(refs & allowed) >= 2)
        print("All cited filenames retrieved:", bool(refs) and refs <= allowed)


def main():
    embeddings, llm = load_models()
    documents = load_documents(NETWORK)
    print("\n=== 2.1 Chunking comparison ===")
    # Vary one parameter at a time, with (500, 100) as the baseline.
    base_index = None
    for size, overlap in [(250, 100), (500, 100), (800, 100), (500, 0)]:
        print(f"\n--- chunk_size={size}, chunk_overlap={overlap} ---")
        index, _ = build_index(documents, embeddings, size, overlap)
        if (size, overlap) == (500, 100):
            base_index = index
        ask_question(make_chain(index, llm, k=3), COMPARE_QUESTION)

    print("\n=== 2.3 Prompt comparison ===")
    # Same knowledge base, question, k and source labels for every prompt.
    for name, template in [("baseline", BASE_TEMPLATE), ("JSON", JSON_TEMPLATE),
                           ("JSON + at least two source references", CITATION_TEMPLATE)]:
        print(f"\n--- {name} ---")
        result = ask_question(
            make_chain(base_index, llm, k=3, template=template, labeled=True), COMPARE_QUESTION
        )
        if name != "baseline":
            inspect_json(result["result"], result["source_documents"], name != "JSON")

    print("\n=== 2.4 Retrieval k comparison ===")
    # Only k changes. Retrieval sources and generated answers are both recorded.
    for k in (1, 3, 5):
        print(f"\n--- k={k} ---")
        result = ask_question(make_chain(base_index, llm, k=k), COMPARE_QUESTION)
        print("Distinct source files:", len({doc.metadata["filename"] for doc in result["source_documents"]}))
    print("\n2.2 Model choice: discuss the alternative embedding/LLM models in the report.")


if __name__ == "__main__":
    main()
