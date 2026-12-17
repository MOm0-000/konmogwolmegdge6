"""Task 1: build an English computer-network knowledge base and test six questions."""
from RAG import NETWORK, NETWORK_QUESTIONS, load_models, load_documents, build_index, make_chain, ask_question


def main():
    embeddings, llm = load_models()
    documents = load_documents(NETWORK)
    index, _ = build_index(documents, embeddings)
    chain = make_chain(index, llm, k=3)
    for question in NETWORK_QUESTIONS:
        ask_question(chain, question)


if __name__ == "__main__":
    main()
