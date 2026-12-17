"""Experiment 6: example RAG system and shared helpers for tasks 1–3."""
from pathlib import Path
import os

# The supplied model directories are local; never silently download a model.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import pipeline
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import HuggingFacePipeline
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent
ASIA = ROOT / "asia_documents"
NETWORK = ROOT / "network_documents"
EMBED_PATH = ROOT / "all-MiniLM-L6-v2"
GPT2_PATH = ROOT / "GPT2"
EXAMPLE_QUESTIONS = [
    "What are some popular dishes in Japanese cuisine?",
    "What is Vietnam known for?",
    "Which countries in Asia are worth visiting?",
]
NETWORK_QUESTIONS = [
    "How does ARP resolve an IPv4 address to a MAC address?",
    "What does an IPv4 router do when forwarding a packet?",
    "How does ICMP help diagnose network problems?",
    "How does UDP differ from TCP in reliability and delivery?",
    "What are the three steps of the TCP connection handshake?",
    "How do DNS and HTTP work together when opening a website?",
]
COMPARE_QUESTION = NETWORK_QUESTIONS[3]
BASE_TEMPLATE = """Answer the question based only on the following context:

Context:
{context}

Question: {question}

Helpful Answer:"""


def load_models():
    for path in (EMBED_PATH, GPT2_PATH):
        if not path.is_dir() or not any(
            p.is_file() and p.stat().st_size > 1024 * 1024
            for pattern in ("*.safetensors", "pytorch_model*.bin")
            for p in path.glob(pattern)
        ):
            raise FileNotFoundError(
                f"Missing local model weights in {path}. "
                "Copy the complete model directory from the original experiment package."
            )
    gpu = torch.cuda.is_available()
    print(f"Device: {'cuda:0' if gpu else 'cpu'}", flush=True)
    embeddings = HuggingFaceEmbeddings(
        model_name=str(EMBED_PATH), model_kwargs={"device": "cuda:0" if gpu else "cpu"}
    )
    generator = pipeline(
        "text-generation", model=str(GPT2_PATH), tokenizer=str(GPT2_PATH),
        device=0 if gpu else -1, max_new_tokens=200,
        do_sample=False, return_full_text=False,
    )
    generator.tokenizer.pad_token = generator.tokenizer.eos_token
    generator.model.generation_config.pad_token_id = generator.tokenizer.eos_token_id
    llm = HuggingFacePipeline(pipeline=generator)
    print("Local models loaded successfully.", flush=True)
    return embeddings, llm


def load_documents(folder):
    documents = []
    for path in sorted(Path(folder).glob("*.txt")):
        documents.extend(TextLoader(str(path), encoding="utf-8").load())
    if not documents:
        raise FileNotFoundError(f"No .txt documents in {folder}")
    print(f"Loaded {len(documents)} documents from {Path(folder).name}")
    return documents


def build_index(documents, embeddings, chunk_size=500, chunk_overlap=100, example=False):
    # Keep the teacher's original splitter for the example. For our own KB,
    # recursive splitting handles long paragraphs while respecting chunk_size.
    splitter_cls = CharacterTextSplitter if example else RecursiveCharacterTextSplitter
    splitter = splitter_cls(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    lengths = [len(doc.page_content) for doc in chunks]
    for i, doc in enumerate(chunks, 1):
        doc.metadata["chunk_id"] = str(i)
        doc.metadata["filename"] = Path(doc.metadata["source"]).name
    print(f"chunk_size={chunk_size}, overlap={chunk_overlap}, chunks={len(chunks)}, "
          f"min={min(lengths)}, mean={sum(lengths)/len(lengths):.1f}, max={max(lengths)} chars")
    return FAISS.from_documents(chunks, embeddings), chunks


def make_chain(index, llm, k=3, chain_type="stuff", template=BASE_TEMPLATE, labeled=False):
    kwargs = {}
    if chain_type == "stuff":
        kwargs["prompt"] = PromptTemplate.from_template(template)
        if labeled:
            kwargs["document_prompt"] = PromptTemplate.from_template(
                "Source: {filename}\n{page_content}"
            )
    # Refine uses its built-in question/refine prompts, as in the manual.
    return RetrievalQA.from_chain_type(
        llm=llm, chain_type=chain_type,
        retriever=index.as_retriever(search_kwargs={"k": k}),
        return_source_documents=True, chain_type_kwargs=kwargs,
    )


def show_sources(documents):
    for i, doc in enumerate(documents, 1):
        name = Path(doc.metadata.get("source", "Unknown")).name
        print(f"Source {i}: {name} (chunk {doc.metadata.get('chunk_id', '?')})")


def ask_question(chain, question, callbacks=None):
    print(f"\nQuestion: {question}", flush=True)
    result = chain.invoke({"query": question}, config={"callbacks": callbacks or []})
    print("Answer:")
    print(result["result"])
    print("\nSources:")
    show_sources(result["source_documents"])
    print("-" * 60, flush=True)
    return result


def main():
    embeddings, llm = load_models()
    documents = load_documents(ASIA)
    index, _ = build_index(documents, embeddings, example=True)
    chain = make_chain(index, llm)
    for question in EXAMPLE_QUESTIONS:
        ask_question(chain, question)


if __name__ == "__main__":
    main()
