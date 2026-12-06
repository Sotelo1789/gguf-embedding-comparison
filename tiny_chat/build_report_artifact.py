#!/usr/bin/env python3
"""Build the canonical Data Analytics report artifact from experiment outputs."""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT = ROOT / "results" / "experiment.json"
DEFAULT_ANALYSIS = ROOT / "results" / "analysis"
DEFAULT_OUTPUT = ROOT / "output" / "report" / "artifact.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value: str) -> float:
    return float(value)


def integer(value: str) -> int:
    return int(value)


def format_distance(value: float) -> str:
    return f"{value:.3f}"


def report_sources(generated_at: str) -> list[dict[str, object]]:
    return [
        {
            "id": "local_pairwise_analysis",
            "label": "All pairwise cosine distances",
            "path": "results/analysis/pairwise_distances.csv",
            "query": {
                "engine": "DuckDB",
                "language": "sql",
                "sql": "SELECT model_id, model_label, response_a, response_b, topic_a, topic_b, pair_type, cosine_distance FROM read_csv_auto('results/analysis/pairwise_distances.csv', header = true);",
                "description": "Loads every saved pairwise cosine distance produced by tiny_chat/analyze_embeddings.py.",
                "executed_at": generated_at,
                "tables_used": ["results/analysis/pairwise_distances.csv"],
                "filters": [
                    "Five Qwen3.5 responses only",
                    "Same-topic pairs fixed before analysis: q1-q2 and q3-q4",
                    "All 10 unique response pairs retained for each embedding model",
                ],
                "metric_definitions": [
                    "Cosine distance = 1 - cosine similarity after L2 normalization.",
                ],
            },
        },
        {
            "id": "local_model_metrics",
            "label": "Pairwise-distance model metrics",
            "path": "results/analysis/model_metrics.csv",
            "query": {
                "engine": "DuckDB",
                "language": "sql",
                "sql": "SELECT * FROM read_csv_auto('results/analysis/model_metrics.csv', header = true);",
                "description": "Loads the distribution summaries and separation metrics computed by tiny_chat/analyze_embeddings.py.",
                "executed_at": generated_at,
                "tables_used": ["results/analysis/model_metrics.csv"],
                "filters": ["One summary row per embedding model", "All 10 pairwise distances included"],
                "metric_definitions": [
                    "Pairwise AUC = probability that a different-topic distance exceeds a same-topic distance; ties count as 0.5.",
                    "Relative separation = (different-topic mean - same-topic mean) / different-topic mean.",
                    "Standardized separation = mean separation gap divided by the sample standard deviation across all 10 pairwise distances.",
                    "Exact p-value enumerates all 15 assignments of five items into two paired topics and one singleton.",
                ],
            },
        },
        {
            "id": "chat_outputs",
            "label": "Qwen3.5 generated responses and full embedding vectors",
            "path": "results/experiment.json",
            "query": {
                "engine": "DuckDB",
                "language": "sql",
                "sql": "SELECT id, topic, question, response, words FROM read_csv_auto('results/analysis/responses.csv', header = true);",
                "description": "Loads the five exact chat responses generated through llama.cpp b10549.",
                "executed_at": generated_at,
                "tables_used": ["results/analysis/responses.csv", "results/experiment.json"],
                "filters": ["temperature 0.2", "top_p 0.9", "seed 114", "maximum 220 output tokens"],
                "metric_definitions": ["Each response is embedded once by each embedding model."],
            },
        },
        {
            "id": "model_documentation",
            "label": "Official model documentation",
            "href": "https://ai.google.dev/gemma/docs/embeddinggemma/model_card",
            "query": {
                "engine": "DuckDB",
                "language": "sql",
                "sql": "SELECT * FROM (VALUES ('EmbeddingGemma 300M BF16', 308.0, 768, 2048, '100+ languages', 'BF16', 584.1), ('BGE-small-en-v1.5 F16', 33.2, 384, 512, 'English', 'F16', 64.5)) AS specs(model, parameters_m, embedding_dimensions, context_tokens, language_scope, gguf_precision, gguf_size_mib);",
                "description": "Compiled model characteristics from Google, BAAI, Qwen, and the corresponding Unsloth GGUF repositories.",
                "tables_used": [
                    "https://ai.google.dev/gemma/docs/embeddinggemma/model_card",
                    "https://huggingface.co/BAAI/bge-small-en-v1.5",
                    "https://huggingface.co/Qwen/Qwen3.5-0.8B",
                    "https://huggingface.co/unsloth/embeddinggemma-300m-GGUF",
                    "https://huggingface.co/unsloth/bge-small-en-v1.5-GGUF",
                    "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF",
                ],
                "filters": ["Model specifications current at report generation time"],
                "metric_definitions": ["Parameter and embedding-dimension counts are model-card values; GGUF sizes are local file sizes."],
            },
        },
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    experiment = json.loads(args.experiment.read_text(encoding="utf-8"))
    metrics = read_csv(args.analysis_dir / "model_metrics.csv")
    pairs = read_csv(args.analysis_dir / "pairwise_distances.csv")
    metrics_by_id = {row["model_id"]: row for row in metrics}
    gemma = metrics_by_id["embeddinggemma-300m-bf16"]
    bge = metrics_by_id["bge-small-en-v1.5-f16"]
    generated_at = str(experiment["experiment"]["generated_at_utc"])
    report_generated_at = datetime.now(timezone.utc).isoformat()

    distribution_rows: list[dict[str, object]] = []
    pair_index: dict[tuple[str, str], dict[str, object]] = {}
    for row in pairs:
        model_short = "EmbeddingGemma" if row["model_id"].startswith("embeddinggemma") else "BGE-small"
        relation = "Same topic" if row["pair_type"] == "same_topic" else "Different topic"
        pair_label = f"{row['response_a']}-{row['response_b']}"
        distribution_rows.append(
            {
                "group": f"{model_short}: {relation}",
                "model": model_short,
                "model_id": row["model_id"],
                "pair_type": relation,
                "pair_label": pair_label,
                "response_a": row["response_a"],
                "response_b": row["response_b"],
                "topic_a": row["topic_a"],
                "topic_b": row["topic_b"],
                "cosine_distance": number(row["cosine_distance"]),
            }
        )
        key = (row["response_a"], row["response_b"])
        pair_record = pair_index.setdefault(
            key,
            {
                "pair": pair_label,
                "relationship": relation,
                "topic_a": row["topic_a"],
                "topic_b": row["topic_b"],
            },
        )
        if model_short == "EmbeddingGemma":
            pair_record["embeddinggemma_distance"] = number(row["cosine_distance"])
        else:
            pair_record["bge_distance"] = number(row["cosine_distance"])

    pair_table_rows = list(pair_index.values())
    comparison_rows = [
        {
            "model": "EmbeddingGemma 300M BF16",
            "dimensions": integer(gemma["dimensions"]),
            "same_topic_mean": number(gemma["same_topic_mean"]),
            "different_topic_mean": number(gemma["different_topic_mean"]),
            "standardized_gap": number(gemma["standardized_separation_gap"]),
            "relative_gap": number(gemma["relative_separation_gap"]),
            "pairwise_auc": number(gemma["pairwise_auc"]),
            "nearest_partner_accuracy": number(gemma["nearest_partner_accuracy"]),
            "exact_p": number(gemma["exact_randomization_p"]),
        },
        {
            "model": "BGE-small-en-v1.5 F16",
            "dimensions": integer(bge["dimensions"]),
            "same_topic_mean": number(bge["same_topic_mean"]),
            "different_topic_mean": number(bge["different_topic_mean"]),
            "standardized_gap": number(bge["standardized_separation_gap"]),
            "relative_gap": number(bge["relative_separation_gap"]),
            "pairwise_auc": number(bge["pairwise_auc"]),
            "nearest_partner_accuracy": number(bge["nearest_partner_accuracy"]),
            "exact_p": number(bge["exact_randomization_p"]),
        },
    ]

    model_specs = [
        {
            "model": "EmbeddingGemma 300M BF16",
            "parameters_m": 308.0,
            "embedding_dimensions": 768,
            "context_tokens": 2048,
            "language_scope": "100+ languages",
            "gguf_precision": "BF16",
            "gguf_size_mib": round(612429792 / 1024 / 1024, 1),
        },
        {
            "model": "BGE-small-en-v1.5 F16",
            "parameters_m": 33.2,
            "embedding_dimensions": 384,
            "context_tokens": 512,
            "language_scope": "English",
            "gguf_precision": "F16",
            "gguf_size_mib": round(67582560 / 1024 / 1024, 1),
        },
    ]

    response_rows = [
        {
            "id": row["id"],
            "topic": row["topic"].replace("_", " ").title(),
            "question": row["text"],
            "response": row["response"],
            "words": len(str(row["response"]).split()),
        }
        for row in experiment["responses"]
    ]
    responses_csv = args.analysis_dir / "responses.csv"
    with responses_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "topic", "question", "response", "words"])
        writer.writeheader()
        writer.writerows(response_rows)

    chart_bytes = (args.analysis_dir / "pairwise_distance_distributions.png").read_bytes()
    chart_data_uri = "data:image/png;base64," + base64.b64encode(chart_bytes).decode("ascii")
    static_chart_html = (
        '<figure style="margin:0;break-inside:avoid">'
        f'<img src="{chart_data_uri}" alt="Dot distribution of same-topic and different-topic cosine distances for EmbeddingGemma and BGE-small" '
        'style="display:block;width:100%;height:auto" />'
        '<figcaption style="margin-top:8px;color:#5b6472;font-size:0.9rem">'
        'Each dot is one unique response pair. Horizontal strokes mark group means. '
        'Source: results/analysis/pairwise_distances.csv.'
        '</figcaption></figure>'
    )
    response_blocks = []
    for row in response_rows:
        response_id = html.escape(str(row["id"]))
        topic = html.escape(str(row["topic"]))
        question = html.escape(str(row["question"]))
        response = html.escape(str(row["response"]))
        words = int(row["words"])
        response_blocks.append(
            {
                "id": f"response_card_{response_id}",
                "type": "html",
                "body": (
                    '<article style="break-inside:avoid;border:1px solid #e2e6eb;border-radius:12px;'
                    'padding:16px 18px;margin:0 0 14px;background:#fff">'
                    f'<h3 style="margin:0 0 10px;font-size:1.08rem">{response_id} · {topic}</h3>'
                    f'<p style="margin:0 0 9px;line-height:1.45"><strong>Question:</strong> {question}</p>'
                    f'<p style="margin:0;line-height:1.52"><strong>Qwen3.5 response:</strong> {response}</p>'
                    f'<p style="margin:9px 0 0;color:#6b7280;font-size:0.82rem">{words} words</p>'
                    '</article>'
                ),
            }
        )

    headline_metrics = [
        {
            "gemma_auc": number(gemma["pairwise_auc"]),
            "bge_auc": number(bge["pairwise_auc"]),
            "gemma_standardized_gap": number(gemma["standardized_separation_gap"]),
            "bge_standardized_gap": number(bge["standardized_separation_gap"]),
            "bge_relative_gap": number(bge["relative_separation_gap"]),
            "gemma_relative_gap": number(gemma["relative_separation_gap"]),
        }
    ]

    sources = report_sources(generated_at)
    title = "GGUF Embedding Model Comparison"
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": title,
            "description": "A controlled comparison of two dedicated GGUF embedding models applied to five Qwen3.5 responses.",
            "generatedAt": report_generated_at,
            "cards": [
                {
                    "id": "auc_card",
                    "description": "Probability that a different-topic response pair is farther apart than a same-topic pair.",
                    "dataset": "headline_metrics",
                    "sourceId": "local_model_metrics",
                    "metrics": [
                        {"label": "EmbeddingGemma AUC", "field": "gemma_auc", "format": "number"},
                        {"label": "BGE AUC", "field": "bge_auc", "format": "number"},
                    ],
                },
                {
                    "id": "standardized_gap_card",
                    "description": "Mean between-topic minus within-topic distance, scaled by the standard deviation of all ten distances.",
                    "dataset": "headline_metrics",
                    "sourceId": "local_model_metrics",
                    "metrics": [
                        {"label": "EmbeddingGemma standardized gap", "field": "gemma_standardized_gap", "format": "number"},
                        {"label": "BGE standardized gap", "field": "bge_standardized_gap", "format": "number"},
                    ],
                },
                {
                    "id": "relative_gap_card",
                    "description": "Share of the different-topic mean that remains after subtracting the same-topic mean.",
                    "dataset": "headline_metrics",
                    "sourceId": "local_model_metrics",
                    "metrics": [
                        {"label": "BGE relative gap", "field": "bge_relative_gap", "format": "percent"},
                        {"label": "EmbeddingGemma relative gap", "field": "gemma_relative_gap", "format": "percent"},
                    ],
                },
            ],
            "charts": [
                {
                    "id": "distance_distribution_chart",
                    "title": "Pairwise cosine-distance distributions",
                    "subtitle": "All 10 unique response pairs per model: 2 same-topic and 8 different-topic pairs",
                    "showDescription": True,
                    "intent": "distribution",
                    "question": "Do the models keep related answers close while separating unrelated answers?",
                    "rationale": "A box plot summarizes the location and spread of every pairwise distance without reducing the evidence to one mean.",
                    "type": "boxPlot",
                    "dataset": "pairwise_distances",
                    "sourceId": "local_pairwise_analysis",
                    "encodings": {
                        "x": {"field": "group", "type": "nominal", "label": "Model and pair type"},
                        "y": {"field": "cosine_distance", "type": "quantitative", "label": "Cosine distance"},
                        "tooltip": [
                            {"field": "pair_label", "type": "text", "label": "Response pair"},
                            {"field": "topic_a", "type": "text", "label": "Topic A"},
                            {"field": "topic_b", "type": "text", "label": "Topic B"},
                            {"field": "cosine_distance", "type": "quantitative", "label": "Distance"},
                        ],
                    },
                    "xAxisTitle": "Model and semantic relationship",
                    "yAxisTitle": "Cosine distance (larger means less similar)",
                    "valueFormat": "number",
                    "layout": "full",
                    "maxRows": 20,
                    "surface": {"columns": 12},
                }
            ],
            "tables": [
                {
                    "id": "comparison_metrics_table",
                    "title": "Model separation metrics",
                    "subtitle": "Five responses, ten unique pairs per model; values shown at full comparison precision",
                    "showDescription": True,
                    "dataset": "comparison_metrics",
                    "density": "spacious",
                    "sourceId": "local_model_metrics",
                    "defaultSort": {"field": "standardized_gap", "direction": "desc"},
                    "columns": [
                        {"field": "model", "label": "Model", "type": "text"},
                        {"field": "dimensions", "label": "Dimensions", "type": "number", "format": "number"},
                        {"field": "same_topic_mean", "label": "Same-topic mean", "type": "number", "format": "number"},
                        {"field": "different_topic_mean", "label": "Different-topic mean", "type": "number", "format": "number"},
                        {"field": "standardized_gap", "label": "Std. gap", "type": "number", "format": "number"},
                        {"field": "relative_gap", "label": "Relative gap", "type": "percent", "format": "percent"},
                        {"field": "pairwise_auc", "label": "AUC", "type": "number", "format": "number"},
                        {"field": "nearest_partner_accuracy", "label": "NN accuracy", "type": "percent", "format": "percent"},
                        {"field": "exact_p", "label": "Exact p", "type": "number", "format": "number"},
                    ],
                },
                {
                    "id": "pair_distances_table",
                    "title": "All pairwise cosine distances",
                    "subtitle": "The two predefined same-topic pairs are q1-q2 and q3-q4; all other pairs are different-topic",
                    "showDescription": True,
                    "dataset": "pair_distance_comparison",
                    "density": "comfortable",
                    "sourceId": "local_pairwise_analysis",
                    "defaultSort": {"field": "pair", "direction": "asc"},
                    "columns": [
                        {"field": "pair", "label": "Pair", "type": "text"},
                        {"field": "relationship", "label": "Relationship", "type": "text"},
                        {"field": "embeddinggemma_distance", "label": "EmbeddingGemma", "type": "number", "format": "number"},
                        {"field": "bge_distance", "label": "BGE-small", "type": "number", "format": "number"},
                    ],
                },
                {
                    "id": "model_specs_table",
                    "title": "Embedding model specifications",
                    "subtitle": "Dedicated embedding models at approximately 16-bit precision; local GGUF file sizes",
                    "showDescription": True,
                    "dataset": "model_specs",
                    "density": "spacious",
                    "sourceId": "model_documentation",
                    "defaultSort": {"field": "parameters_m", "direction": "desc"},
                    "columns": [
                        {"field": "model", "label": "Model", "type": "text"},
                        {"field": "parameters_m", "label": "Parameters (M)", "type": "number", "format": "number"},
                        {"field": "embedding_dimensions", "label": "Dimensions", "type": "number", "format": "number"},
                        {"field": "context_tokens", "label": "Context tokens", "type": "number", "format": "number"},
                        {"field": "language_scope", "label": "Language scope", "type": "text"},
                        {"field": "gguf_precision", "label": "GGUF precision", "type": "text"},
                        {"field": "gguf_size_mib", "label": "File size (MiB)", "type": "number", "format": "number"},
                    ],
                },
                {
                    "id": "responses_table",
                    "title": "Five Qwen3.5 chat responses",
                    "subtitle": "Independent prompts generated with Qwen3.5-0.8B Q4_K_M, temperature 0.2, top_p 0.9, seed 114",
                    "showDescription": True,
                    "dataset": "responses",
                    "density": "spacious",
                    "sourceId": "chat_outputs",
                    "defaultSort": {"field": "id", "direction": "asc"},
                    "columns": [
                        {"field": "id", "label": "ID", "type": "text"},
                        {"field": "topic", "label": "Topic", "type": "text"},
                        {"field": "question", "label": "Question", "type": "text"},
                        {"field": "response", "label": "Response", "type": "text"},
                        {"field": "words", "label": "Words", "type": "number", "format": "number"},
                    ],
                },
            ],
            "sources": sources,
            "blocks": [
                {"id": "title", "type": "markdown", "body": f"# {title}"},
                {
                    "id": "technical_summary",
                    "type": "markdown",
                    "sourceId": "local_model_metrics",
                    "body": (
                        "## Technical summary\n\n"
                        "**Guide Question 1: the five-response experiment does not show a decisive objective winner.** "
                        "Both embedding models ranked every different-topic pair above both same-topic pairs (pairwise AUC 1.00) "
                        "and gave the expected nearest topic partner for all four responses that had one (4/4). "
                        f"EmbeddingGemma has the slightly larger scale-standardized separation ({number(gemma['standardized_separation_gap']):.3f} versus {number(bge['standardized_separation_gap']):.3f}), "
                        f"while BGE has the slightly larger relative separation ({number(bge['relative_separation_gap']):.2%} versus {number(gemma['relative_separation_gap']):.2%}). "
                        "Those opposite, sub-1% tiebreakers mean the objective local result is practical equivalence, not a defensible win.\n\n"
                        "**Guide Question 2: the model specifications explain different tradeoffs, not an automatic quality ranking.** "
                        "EmbeddingGemma has about 9.3x as many parameters, 2x the output dimensions, 4x the context window, and multilingual training; "
                        "BGE-small is far lighter and achieved the same perfect rank separation on this short English sample."
                    ),
                },
                {"id": "headline_metrics_block", "type": "metric-strip", "cardIds": ["auc_card", "standardized_gap_card", "relative_gap_card"]},
                {
                    "id": "distribution_finding",
                    "type": "markdown",
                    "sourceId": "local_pairwise_analysis",
                    "body": (
                        "## Both models cleanly separate the intended topics\n\n"
                        "The distance distributions show a wide empty band between same-topic and different-topic pairs for both models. "
                        f"EmbeddingGemma's same-topic mean is {format_distance(number(gemma['same_topic_mean']))} and its different-topic mean is {format_distance(number(gemma['different_topic_mean']))}; "
                        f"BGE's corresponding means are {format_distance(number(bge['same_topic_mean']))} and {format_distance(number(bge['different_topic_mean']))}. "
                        "Read lower same-topic distances as stronger compression of related answers and higher different-topic distances as stronger separation of unrelated answers. "
                        "Because raw cosine-distance scales are model-family dependent, the rank and normalized gaps are the fairer cross-model evidence."
                    ),
                },
                {"id": "distance_distribution_static", "type": "html", "body": static_chart_html},
                {"id": "distance_distribution_block", "type": "chart", "chartId": "distance_distribution_chart"},
                {
                    "id": "metrics_interpretation",
                    "type": "markdown",
                    "sourceId": "local_model_metrics",
                    "body": (
                        "## The scale-aware comparison is effectively a tie\n\n"
                        f"EmbeddingGemma's standardized gap is {number(gemma['standardized_separation_gap']):.3f}, only "
                        f"{(number(gemma['standardized_separation_gap']) - number(bge['standardized_separation_gap'])):.3f} above BGE. "
                        f"BGE's relative gap is {number(bge['relative_separation_gap']):.2%}, only "
                        f"{(number(bge['relative_separation_gap']) - number(gemma['relative_separation_gap'])):.2%} above EmbeddingGemma. "
                        "The exact one-sided randomization result is p = 0.067 for both, the smallest possible value with this five-item two-pair design. "
                        "This is strong descriptive separation but insufficient evidence for a universal model-quality claim."
                    ),
                },
                {"id": "comparison_metrics_block", "type": "table", "tableId": "comparison_metrics_table"},
                {
                    "id": "pair_values_intro",
                    "type": "markdown",
                    "body": "## The complete pairwise evidence is auditable\n\nThe table below contains every distance used in the distribution summaries. No pairs were removed, winsorized, or selectively reported.",
                },
                {"id": "pair_distances_block", "type": "table", "tableId": "pair_distances_table"},
                {
                    "id": "scope_definitions",
                    "type": "markdown",
                    "sourceId": "local_pairwise_analysis",
                    "body": (
                        "## Scope, data, and metric definitions\n\n"
                        "The unit of analysis is one unique pair among five independently generated chat responses. "
                        "The questions were fixed to create two semantically related pairs: q1-q2 for Python iteration and q3-q4 for photosynthesis; q5 is a history singleton. "
                        "This yields 10 unique pairs per embedding model: 2 same-topic and 8 different-topic.\n\n"
                        "Cosine distance is 1 minus cosine similarity after L2 normalization. Pairwise AUC is scale-free and equals the probability that a randomly selected different-topic pair is farther apart than a randomly selected same-topic pair. "
                        "Nearest-partner accuracy asks whether each of q1-q4 retrieves the other response from its intended topic as the closest neighbor."
                    ),
                },
                {
                    "id": "methodology",
                    "type": "markdown",
                    "sourceId": "local_pairwise_analysis",
                    "body": (
                        "## Methodology preserves the same text across both models\n\n"
                        "Qwen3.5-0.8B Q4_K_M answered all five prompts through llama.cpp b10549 with temperature 0.2, top_p 0.9, seed 114, and a 220-token cap. "
                        "Each saved response was embedded once by each dedicated embedding model. EmbeddingGemma used its documented semantic-similarity prefix (`task: sentence similarity | query:`); BGE used raw response text, consistent with the BGE v1.5 no-instruction usage. "
                        "The scripts saved the complete 768- and 384-dimensional vectors before calculating all unique pairwise distances."
                    ),
                },
                {
                    "id": "parameter_meaning",
                    "type": "markdown",
                    "body": (
                        "## More parameters buy representational capacity, while BGE buys efficiency\n\n"
                        "**EmbeddingGemma is the more capable general-purpose specification.** Its 308M parameters provide about 9.3x the learned capacity of BGE-small's 33.2M parameters. "
                        "Its 768-dimensional output can encode more independent directions than BGE's 384-dimensional output, and its 2,048-token context is four times BGE's 512-token context. "
                        "It is also trained for 100+ languages and supports Matryoshka truncation to smaller dimensions. These properties matter for multilingual, long-text, clustering, and retrieval workloads.\n\n"
                        "**BGE-small is the better efficiency result for this assignment's short English responses.** Its F16 GGUF is about 64.5 MiB versus 584.1 MiB for EmbeddingGemma BF16, yet it matches EmbeddingGemma on AUC and nearest-neighbor accuracy here. "
                        "Parameter count alone never proves that a representation is better: training data, objective, pooling, prompts, embedding dimension, and the target language all matter."
                    ),
                },
                {"id": "model_specs_block", "type": "table", "tableId": "model_specs_table"},
                {
                    "id": "limitations",
                    "type": "markdown",
                    "sourceId": "local_model_metrics",
                    "body": (
                        "## Limitations and robustness checks keep the conclusion narrow\n\n"
                        "Only five responses were available, so the 10 distances are not statistically independent because pairs share responses. "
                        "The exact randomization test avoids a normality assumption, but its resolution is coarse: only 15 label arrangements exist and the smallest attainable one-sided p-value is 1/15 = 0.067. "
                        "The two normalized gap measures disagree by less than 1%, so naming a winner would depend on an arbitrary tiebreaker.\n\n"
                        "The prompts cover only short English educational answers from one small chat model. The result does not establish multilingual quality, long-document retrieval, robustness to paraphrase, or performance on a standard benchmark."
                    ),
                },
                {
                    "id": "recommendation",
                    "type": "markdown",
                    "body": (
                        "## Recommended decision\n\n"
                        "- Treat the local five-response result as a tie in feature representation.\n"
                        "- Choose BGE-small when memory, disk, and latency dominate and the workload is short English text.\n"
                        "- Choose EmbeddingGemma when multilingual coverage, longer context, flexible dimensions, or a broader general-purpose embedding model matters.\n"
                        "- For a defensible universal ranking, repeat the same frozen pipeline on at least 50-100 labeled text pairs or a standard MTEB subset and report confidence intervals."
                    ),
                },
                {
                    "id": "responses_intro",
                    "type": "markdown",
                    "sourceId": "chat_outputs",
                    "body": "## The five model responses used as embedding inputs\n\nThese are the exact saved texts. Full vectors, inference settings, and token usage remain in `results/experiment.json`.",
                },
                *response_blocks,
                {
                    "id": "further_questions",
                    "type": "markdown",
                    "body": (
                        "## Further questions\n\n"
                        "- Do the models keep the same ordering on paraphrases, negations, and near-duplicate technical answers?\n"
                        "- Does EmbeddingGemma's advantage widen for Filipino or multilingual responses?\n"
                        "- How much quality is retained when EmbeddingGemma is truncated to 384 dimensions for an equal-dimensional comparison?\n"
                        "- Does quantizing both embedding models to Q8_0 or Q4_0 change the pairwise ordering?"
                    ),
                },
                {
                    "id": "documentation",
                    "type": "markdown",
                    "body": (
                        "## Model documentation and reproducibility\n\n"
                        "- [EmbeddingGemma model card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card)\n"
                        "- [BAAI BGE-small-en-v1.5 model card](https://huggingface.co/BAAI/bge-small-en-v1.5)\n"
                        "- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)\n"
                        "- [Unsloth EmbeddingGemma GGUF](https://huggingface.co/unsloth/embeddinggemma-300m-GGUF)\n"
                        "- [Unsloth BGE-small GGUF](https://huggingface.co/unsloth/bge-small-en-v1.5-GGUF)\n"
                        "- [Unsloth Qwen3.5 GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF)\n"
                        "- Reproduction code: `tiny_chat/run_experiment.py` and `tiny_chat/analyze_embeddings.py`"
                    ),
                },
            ],
        },
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "ready",
            "datasets": {
                "headline_metrics": headline_metrics,
                "pairwise_distances": distribution_rows,
                "comparison_metrics": comparison_rows,
                "pair_distance_comparison": pair_table_rows,
                "model_specs": model_specs,
                "responses": response_rows,
            },
            "accessIssues": [],
        },
        "sources": sources,
        "package_info": {
            "title": title,
            "generated_at": report_generated_at,
            "snapshot_generated_at": generated_at,
            "audience": "technical",
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    source_notes = {
        "report_spine": {
            "question": "Which of the two embedding models represents semantic relationships better in the five-response experiment, and what do their specifications imply?",
            "decision_useful_answer": "No decisive local winner; BGE is the efficiency choice and EmbeddingGemma is the broader-capability choice.",
            "unit": "unique response pair",
            "comparison": "same-topic versus different-topic cosine distances",
            "caveat": "Five responses provide descriptive evidence only.",
        },
        "chart_map": [
            {
                "section": "Both models cleanly separate the intended topics",
                "question": "Are different-topic distances consistently larger than same-topic distances?",
                "family": "Distribution",
                "type": "boxPlot",
                "fields": ["group", "cosine_distance", "pair_label", "topic_a", "topic_b"],
                "takeaway": "Both models show complete local separation; cross-model differences are small after normalization.",
                "palette": "single-root preferred with neutral scaffolding",
                "delivery": "output/report/report.html and output/pdf/gguf_embedding_model_comparison.pdf",
                "static_representation": "results/analysis/pairwise_distance_distributions.png",
            }
        ],
        "omissions": ["No trend chart: the data are pairwise comparisons, not time series."],
    }
    (args.output.parent / "source_notes.json").write_text(json.dumps(source_notes, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
