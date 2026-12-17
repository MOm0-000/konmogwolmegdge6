"""Task 3: compare the LangChain stuff and refine QA chains."""
from time import perf_counter
import torch
from langchain_core.callbacks import BaseCallbackHandler
from RAG import NETWORK, COMPARE_QUESTION, load_models, load_documents, build_index, make_chain, show_sources


class LLMCallCounter(BaseCallbackHandler):
    def __init__(self):
        self.calls = 0

    def on_llm_start(self, serialized, prompts, **kwargs):
        # Count each actual LLM input prompt observed by the LangChain callback.
        self.calls += len(prompts)


def main():
    embeddings, llm = load_models()
    documents = load_documents(NETWORK)
    index, _ = build_index(documents, embeddings)
    # Warm up the same model before timing either chain (excluded from counts).
    llm.invoke("Question: What is a network?\nAnswer:", pipeline_kwargs={"max_new_tokens": 4})
    print(f"\nQuestion: {COMPARE_QUESTION}")
    records = []
    for kind in ("stuff", "refine"):
        chain = make_chain(index, llm, k=3, chain_type=kind)
        counter = LLMCallCounter()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = perf_counter()
        result = chain.invoke({"query": COMPARE_QUESTION}, config={"callbacks": [counter]})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        print(f"\n=== {kind} ===\nAnswer:\n{result['result']}\n\nSources:")
        show_sources(result["source_documents"])
        print(f"Elapsed: {elapsed:.3f} s | LLM calls: {counter.calls}", flush=True)
        records.append((kind, elapsed, counter.calls))
    print("\n=== Summary ===")
    for kind, elapsed, calls in records:
        print(f"{kind:6s} | {elapsed:8.3f} s | LLM calls: {calls}")


if __name__ == "__main__":
    main()
