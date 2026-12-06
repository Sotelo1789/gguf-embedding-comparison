# Comparing GGUF embeddings on local model responses

This submission uses one local GGUF chat model to answer five controlled questions, then embeds every answer with two dedicated GGUF embedding models. It compares the models using all ten unique pairwise cosine distances, with two predefined same-topic pairs and eight different-topic pairs.

## What the distances showed

Both models placed each of the four responses with a predefined partner closest to that partner. The mean different-topic minus same-topic cosine distance was 0.337 for EmbeddingGemma and 0.395 for BGE-small. With five responses and two designated pairs, this is a small worked example. [Compare the recorded metrics](results/analysis/model_metrics.csv).

![Pairwise cosine distance matrices](results/analysis/pairwise_distance_matrices.png)

## Selected models

- Chat: `unsloth/Qwen3.5-0.8B-GGUF`, file `Qwen3.5-0.8B-Q4_K_M.gguf`
- Embedding: `unsloth/embeddinggemma-300m-GGUF`, file `embeddinggemma-300M-BF16.gguf`
- Embedding: `unsloth/bge-small-en-v1.5-GGUF`, file `bge-small-en-v1.5-f16.gguf`

The embedding models use their 16-bit GGUF variants so model precision is not a major confound. The chat model uses Q4_K_M because generation quality is not the variable being compared and this quantization runs comfortably on an 8 GB laptop.

## Local reproduction

Python 3.12 and a recent `llama-server` binary are required. The recorded run used llama.cpp release `b10549` on Apple Silicon.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
python3 tiny_chat/download_models.py
python3 tiny_chat/run_experiment.py
.venv/bin/python tiny_chat/analyze_embeddings.py
```

The default expected llama.cpp server path is `vendor/llama.cpp-bin/llama-b10549/llama-server`. Use `--server /absolute/path/to/llama-server` if it is installed elsewhere.

## Colab/Linux adaptation

The [Colab notebook](embedding-comparison-colab.ipynb) collects the Linux setup, inference, and analysis in one place.

Compile llama.cpp in the Colab session, then pass the generated server path to the experiment script:

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build llama.cpp/build -j 2 --target llama-server
python tiny_chat/download_models.py
python tiny_chat/run_experiment.py --server llama.cpp/build/bin/llama-server
python tiny_chat/analyze_embeddings.py
```

## Outputs

- `results/experiment.json`: prompts, raw chat responses, full embedding vectors, model metadata, and inference settings
- `results/analysis/pairwise_distances.csv`: every pairwise distance for both models
- `results/analysis/model_metrics.csv`: distribution summaries, separation scores, nearest-neighbor accuracy, and exact randomization p-values
- `results/analysis/*.png`: reproducible distribution and distance-matrix figures

Model files and the llama.cpp runtime are deliberately excluded from source control because they are large; their exact URLs and SHA-256 hashes are recorded in `tiny_chat/model_manifest.json`.
