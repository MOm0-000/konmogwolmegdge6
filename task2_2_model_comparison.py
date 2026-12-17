"""Task 2.2: compare two embedding models and two generation models.

Run from the experiment repository: python task2_2_model_comparison.py
The original RAG.py remains unchanged.
"""
import gc
import json
import os
from pathlib import Path
from time import perf_counter

# RAG.py defaults to offline mode. Only this experiment enables downloads.
# These variables must be set before importing Hugging Face libraries.
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

# Import all runtime dependencies before doing any resource downloads.
# Import the dynamically used protobuf/SentencePiece modules explicitly: the
# Mistral fast tokenizer may need its slow tokenizer during initialization.
import torch
import accelerate
import bitsandbytes as bnb
import sentencepiece
import google.protobuf
from sentencepiece import sentencepiece_model_pb2
import safetensors
import sentence_transformers
import faiss
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.models.gpt2.modeling_gpt2 import GPT2LMHeadModel
from transformers.models.mistral.modeling_mistral import MistralForCausalLM
from transformers.models.llama.tokenization_llama import LlamaTokenizer
from transformers.models.llama.tokenization_llama_fast import LlamaTokenizerFast
from langchain_core.documents import Document
from RAG import (
    ROOT, NETWORK, COMPARE_QUESTION, BASE_TEMPLATE,
    HuggingFaceEmbeddings, load_documents, build_index, show_sources,
)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
K = 3
MAX_NEW_TOKENS = 200
DEVICE = "cuda:0"

EMBEDDING_MODELS = [
    ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"),
    ("all-mpnet-base-v2", "sentence-transformers/all-mpnet-base-v2"),
]
GENERATION_MODELS = [
    ("GPT2", "openai-community/gpt2"),
    ("Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3"),
]

# Download only Transformers-compatible safetensors and small model/tokenizer
# configuration files. Avoid downloading duplicate model formats (ONNX, the
# Mistral consolidated.safetensors copy, etc.).
MODEL_FILES = [
    "config.json", "generation_config.json", "model.safetensors",
    "model.safetensors.index.json", "model-*.safetensors",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "tokenizer.model", "tokenizer.model.v3",
    "vocab.txt", "vocab.json", "merges.txt", "spiece.model",
    "modules.json", "config_sentence_transformers.json",
    "sentence_bert_config.json", "*/config.json", "*/model.safetensors",
]


def has_weights(path):
    """Accept real local single-file or complete sharded weights, not LFS pointers."""
    def real_file(file):
        return file.is_file() and file.stat().st_size > 1024 * 1024

    for filename in ("model.safetensors", "pytorch_model.bin"):
        if real_file(path / filename):
            return True
    for filename in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_file = path / filename
        if index_file.is_file():
            try:
                shards = set(json.loads(index_file.read_text(encoding="utf-8"))["weight_map"].values())
            except (ValueError, KeyError, TypeError):
                continue
            if shards and all(real_file(path / shard) for shard in shards):
                return True
    return False


def complete_model(path):
    """Check the files needed by these four known model families."""
    tokenizer_files = (
        (path / "tokenizer.json").is_file()
        or (path / "vocab.txt").is_file()
        or (path / "tokenizer.model").is_file()
        or ((path / "vocab.json").is_file() and (path / "merges.txt").is_file())
    )
    pooling_config = path / "modules.json"
    if pooling_config.is_file():
        try:
            modules = json.loads(pooling_config.read_text(encoding="utf-8"))
            for module in modules:
                if module["type"].endswith(".Pooling"):
                    if not (path / module["path"] / "config.json").is_file():
                        return False
        except (ValueError, TypeError, KeyError):
            return False
    return (path / "config.json").is_file() and tokenizer_files and has_weights(path)


def resolve_model(local_name, repo_id):
    """Project directory -> existing HF cache -> online download into HF cache."""
    local = ROOT / local_name
    if complete_model(local):
        print(f"[Local model] {local}", flush=True)
        return local

    try:
        cached = Path(snapshot_download(repo_id=repo_id, local_files_only=True))
    except LocalEntryNotFoundError:
        cached = None
    if cached is not None and complete_model(cached):
        print(f"[Cached model] {cached}", flush=True)
        return cached

    print(f"[Download model] {repo_id}", flush=True)
    downloaded = Path(snapshot_download(
        repo_id=repo_id,
        allow_patterns=MODEL_FILES,
        local_files_only=False,
        max_workers=4,
    ))
    if not complete_model(downloaded):
        raise FileNotFoundError(f"Incomplete model files in {downloaded}")
    print(f"[Download complete] {downloaded}", flush=True)
    return downloaded


def retrieve(documents, name, embeddings):
    # All resources have already been prepared and tested; no downloads here.
    # Run both embedding models on CPU to leave the whole GPU for generation.
    start = perf_counter()
    index, _ = build_index(documents, embeddings, CHUNK_SIZE, CHUNK_OVERLAP)
    build_time = perf_counter() - start
    # Warm up the query-encoding path before timing it.
    index.similarity_search(COMPARE_QUESTION, k=K)
    start = perf_counter()
    sources = index.similarity_search(COMPARE_QUESTION, k=K)
    retrieval_time = perf_counter() - start

    filenames = {doc.metadata["filename"] for doc in sources}
    expected = {"UDP.txt", "TCP.txt"}  # Relevant documents for this specific question.
    coverage = len(expected & filenames)
    print(f"\n--- Retrieval: {name} ---")
    print(f"Embedding dimension: {index.index.d}")
    print(f"Index build time: {build_time:.3f} s (CPU)")
    print(f"Retrieval time: {retrieval_time:.4f} s (CPU)")
    print(f"Relevant source files covered: {coverage}/2 (UDP.txt, TCP.txt)")
    show_sources(sources)
    print("-" * 60, flush=True)
    return sources, retrieval_time


def load_generator(name, path):
    # This function runs only during preparation, with an existing local path.
    if name == "GPT2":
        model = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, dtype=torch.float32,
        ).to(DEVICE)
        precision = "FP32"
    else:
        # 7B weights do not fit in the user's 8 GB GPU in FP16/BF16.
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(path),
            local_files_only=True,
            dtype=torch.float16,
            quantization_config=quantization,
            device_map={"": 0},
        )
        precision = "4-bit NF4"
    model.eval()
    print(f"[Generator ready] {name} ({precision}, {DEVICE})", flush=True)
    return model, precision


def generate_answer(tokenizer, model, name, sources, max_new_tokens=MAX_NEW_TOKENS):
    # Exactly the same question and document-context template as task 2.
    # Only the instruct model requires its native chat formatting.
    context = "\n\n".join(doc.page_content for doc in sources)
    prompt = BASE_TEMPLATE.format(context=context, question=COMPARE_QUESTION)
    if name != "GPT2":
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
    inputs = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=(name == "GPT2"),
    ).to(DEVICE)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    new_tokens = generated[0, inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, elapsed, int(new_tokens.numel()), peak_gib


def check_environment():
    """Fail before downloading if imports, CUDA or the NF4 backend fail."""
    print("=== Preparation 1/3: environment check ===", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison uses CUDA for 4-bit Mistral inference.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
    print(f"accelerate: {accelerate.__version__}, bitsandbytes: {bnb.__version__}")
    print(f"sentencepiece: {sentencepiece.__version__}, protobuf: {google.protobuf.__version__}")

    # Test an actual NF4 operation, not just whether bitsandbytes can import.
    # This catches unsupported CUDA kernels before starting a large download.
    layer = bnb.nn.Linear4bit(
        256, 256, bias=False, compute_dtype=torch.float16,
        compress_statistics=True, quant_type="nf4",
    ).to(DEVICE)
    with torch.inference_mode():
        output = layer(torch.zeros((1, 256), device=DEVICE, dtype=torch.float16))
    torch.cuda.synchronize()
    if not torch.isfinite(output).all().item():
        raise RuntimeError("bitsandbytes NF4 CUDA smoke test returned non-finite values.")
    del layer, output
    gc.collect()
    torch.cuda.empty_cache()
    print("[PASS] Imports, CUDA and NF4 kernel", flush=True)


def prepare_resources():
    """Resolve every model before any retrieval or measured generation starts."""
    print("\n=== Preparation 2/3: model files ===", flush=True)
    paths = {}
    for name, repo_id in EMBEDDING_MODELS + GENERATION_MODELS:
        paths[name] = resolve_model(name, repo_id)
    print("[PASS] All four model directories are available locally.", flush=True)
    return paths


def prepare_models(paths, documents):
    """Load, tokenize and smoke-test every model before the experiment."""
    print("\n=== Preparation 3/3: load and smoke-test all models ===", flush=True)

    tokenizers = {}
    # Verify both generation tokenizers/configurations before moving models
    # into GPU memory. A fast tokenizer can still require SentencePiece.
    for name, _ in GENERATION_MODELS:
        AutoConfig.from_pretrained(str(paths[name]), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(
            str(paths[name]), local_files_only=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        text = "Tokenizer smoke test."
        if name != "GPT2":
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False, add_generation_prompt=True,
            )
        if not tokenizer(text)["input_ids"]:
            raise RuntimeError(f"Tokenizer returned no tokens for {name}")
        tokenizers[name] = tokenizer
        print(f"[PASS] {name}: tokenizer and config", flush=True)

    # Both embeddings stay on CPU and are reused in the measured experiment.
    embedding_models = {}
    for name, _ in EMBEDDING_MODELS:
        embeddings = HuggingFaceEmbeddings(
            model_name=str(paths[name]),
            model_kwargs={"device": "cpu", "local_files_only": True},
        )
        vector = embeddings.embed_query(COMPARE_QUESTION)
        if not vector:
            raise RuntimeError(f"Empty embedding from {name}")
        embedding_models[name] = embeddings
        print(f"[PASS] {name}: embedding inference", flush=True)

    # Warm up both actual generation models. Keep GPT-2 in system RAM after
    # its check and Mistral on the GPU. This avoids loading the 7B model twice
    # or keeping two generators in the 8 GB VRAM at once.
    smoke_sources = [
        Document(page_content=documents[0].page_content[:CHUNK_SIZE])
    ]
    generators = {}
    for name, _ in GENERATION_MODELS:
        model, precision = load_generator(name, paths[name])
        generate_answer(
            tokenizers[name], model, name, smoke_sources, max_new_tokens=8,
        )
        if name == "GPT2":
            model.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
        generators[name] = (model, precision)
        print(f"[PASS] {name}: model load and generation", flush=True)

    print("[PASS] All models passed preflight. No further downloads.", flush=True)
    return embedding_models, tokenizers, generators


def main():
    # Dependencies are imported before entering main(). Do not start any
    # experiment until every preparation step succeeds.
    check_environment()
    documents = load_documents(NETWORK)
    if not documents:
        raise RuntimeError(f"No documents found in {NETWORK}")
    model_paths = prepare_resources()
    embedding_models, tokenizers, generators = prepare_models(model_paths, documents)

    print("\n=== 2.2 Model choice comparison ===", flush=True)
    print(f"Question: {COMPARE_QUESTION}")
    print(f"chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}, k={K}, "
          f"max_new_tokens={MAX_NEW_TOKENS}, do_sample=False")

    # Compute top-k once per embedding model, then give the exact same
    # retrieved context to both LLMs.
    retrievals = {}
    for name, _ in EMBEDDING_MODELS:
        retrievals[name] = retrieve(documents, name, embedding_models[name])
    del embedding_models
    gc.collect()

    summary = []
    # Mistral is already on the GPU after preflight. Run it first, release
    # it, and then move the already-loaded GPT-2 back to the GPU.
    # The final summary is displayed in the usual baseline-first order.
    for name, _ in reversed(GENERATION_MODELS):
        model, precision = generators.pop(name)
        tokenizer = tokenizers.pop(name)
        if name == "GPT2":
            model.to(DEVICE)
        first_sources = retrievals[EMBEDDING_MODELS[0][0]][0]
        # Warm up on the actual prompt, with the full retrieved context.
        generate_answer(tokenizer, model, name, first_sources, max_new_tokens=8)
        for embed_name, (sources, retrieval_time) in retrievals.items():
            print(f"\n--- {embed_name} + {name} ---", flush=True)
            print(f"Question: {COMPARE_QUESTION}")
            answer, elapsed, tokens, peak = generate_answer(tokenizer, model, name, sources)
            print("Answer:")
            print(answer)
            print("\nSources:")
            show_sources(sources)
            print(f"Generation time: {elapsed:.3f} s | New tokens: {tokens} | "
                  f"Peak allocated GPU memory: {peak:.2f} GiB")
            print("-" * 60, flush=True)
            summary.append((embed_name, name, precision, retrieval_time, elapsed, tokens, peak))
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== Summary (model loading and warmup excluded) ===")
    print(f"{'Embedding':<20} {'Generator':<28} {'Precision':<12} "
          f"{'Retrieve(s)':>11} {'Generate(s)':>11} {'Tokens':>7} {'GPU GiB':>8}")
    gen_order = {name: i for i, (name, _) in enumerate(GENERATION_MODELS)}
    emb_order = {name: i for i, (name, _) in enumerate(EMBEDDING_MODELS)}
    summary.sort(key=lambda row: (gen_order[row[1]], emb_order[row[0]]))
    for emb, gen, precision, retrieval_time, elapsed, tokens, peak in summary:
        print(f"{emb:<20} {gen:<28} {precision:<12} "
              f"{retrieval_time:>11.4f} {elapsed:>11.3f} {tokens:>7} {peak:>8.2f}")
    print("\nCompare answer correctness manually; the source list is retrieved evidence, "
          "not proof that all generated statements are correct.")


if __name__ == "__main__":
    main()
