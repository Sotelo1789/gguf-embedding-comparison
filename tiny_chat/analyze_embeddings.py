#!/usr/bin/env python3
"""Compare pairwise cosine-distance distributions from the saved experiment."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results" / "experiment.json"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "analysis"
MODEL_COLORS = {
    "embeddinggemma-300m-bf16": "#2E5BFF",
    "bge-small-en-v1.5-f16": "#D97706",
}
PAIR_JITTER = np.array([-0.08, 0.08, -0.05, 0.05, -0.02, 0.02, -0.07, 0.07])


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b)
    return float(1.0 - np.clip(np.dot(a_norm, b_norm), -1.0, 1.0))


def auc_separation(within: list[float], between: list[float]) -> float:
    wins = 0.0
    total = 0
    for same_distance in within:
        for different_distance in between:
            total += 1
            if different_distance > same_distance:
                wins += 1.0
            elif math.isclose(different_distance, same_distance, abs_tol=1e-12):
                wins += 0.5
    return wins / total


def standardized_gap(within: list[float], between: list[float]) -> float:
    values = np.asarray([*within, *between], dtype=float)
    scale = float(values.std(ddof=1))
    return (float(np.mean(between)) - float(np.mean(within))) / scale if scale else 0.0


def relative_gap(within: list[float], between: list[float]) -> float:
    denominator = float(np.mean(between))
    return (denominator - float(np.mean(within))) / denominator if denominator else 0.0


def enumerate_pairings(ids: list[str]) -> list[set[frozenset[str]]]:
    assignments: list[set[frozenset[str]]] = []
    for singleton in ids:
        remaining = [item for item in ids if item != singleton]
        first = remaining[0]
        for partner in remaining[1:]:
            first_pair = frozenset((first, partner))
            second_pair = frozenset(item for item in remaining if item not in first_pair)
            assignment = {first_pair, second_pair}
            if assignment not in assignments:
                assignments.append(assignment)
    return assignments


def exact_randomization_p_value(
    distances: dict[frozenset[str], float],
    observed_same: set[frozenset[str]],
    ids: list[str],
) -> float:
    def gap(same_pairs: set[frozenset[str]]) -> float:
        within = [value for pair, value in distances.items() if pair in same_pairs]
        between = [value for pair, value in distances.items() if pair not in same_pairs]
        return float(np.mean(between) - np.mean(within))

    observed = gap(observed_same)
    null_scores = [gap(assignment) for assignment in enumerate_pairings(ids)]
    return sum(score >= observed - 1e-12 for score in null_scores) / len(null_scores)


def nearest_partner_accuracy(
    distances: dict[frozenset[str], float],
    topics: dict[str, str],
    ids: list[str],
) -> tuple[int, int, float]:
    eligible = [item for item in ids if sum(topics[other] == topics[item] for other in ids) > 1]
    correct = 0
    for item in eligible:
        candidates = [other for other in ids if other != item]
        nearest = min(candidates, key=lambda other: distances[frozenset((item, other))])
        correct += int(topics[nearest] == topics[item])
    return correct, len(eligible), correct / len(eligible)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_distribution_chart(rows: list[dict[str, object]], path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#B8C0CC",
            "axes.labelcolor": "#172033",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
        }
    )
    fig, ax = plt.subplots(figsize=(10.8, 4.1), dpi=180)
    fig.patch.set_facecolor("#F7F8FA")
    ax.set_facecolor("#FFFFFF")

    model_ids = list(dict.fromkeys(str(row["model_id"]) for row in rows))
    positions: dict[tuple[str, str], float] = {}
    labels: list[str] = []
    x_ticks: list[float] = []
    for model_index, model_id in enumerate(model_ids):
        base = model_index * 3.0
        model_label = "EmbeddingGemma 300M" if model_id.startswith("embeddinggemma") else "BGE-small-en-v1.5"
        for group_index, pair_type in enumerate(("same_topic", "different_topic")):
            position = base + group_index
            positions[(model_id, pair_type)] = position
            pair_label = "Same topic" if pair_type == "same_topic" else "Different topic"
            labels.append(f"{model_label}\n{pair_label}")
            x_ticks.append(position)

    for model_id in model_ids:
        color = MODEL_COLORS.get(model_id, "#2E5BFF")
        for pair_type in ("same_topic", "different_topic"):
            values = [float(row["cosine_distance"]) for row in rows if row["model_id"] == model_id and row["pair_type"] == pair_type]
            center = positions[(model_id, pair_type)]
            jitter = PAIR_JITTER[: len(values)]
            ax.scatter(
                center + jitter,
                values,
                s=46,
                color=color,
                alpha=0.86,
                edgecolor="#FFFFFF",
                linewidth=0.8,
                zorder=3,
            )
            mean_value = float(np.mean(values))
            ax.plot([center - 0.24, center + 0.24], [mean_value, mean_value], color="#172033", linewidth=2.2, zorder=4)

    ax.set_title("Pairwise cosine-distance distributions", loc="left", fontsize=15, pad=14)
    ax.text(
        0,
        1.015,
        "Each dot is one response pair; horizontal strokes mark group means (2 same-topic, 8 different-topic pairs per model).",
        transform=ax.transAxes,
        fontsize=9,
        color="#64748B",
        va="bottom",
    )
    ax.set_ylabel("Cosine distance (larger = less similar)")
    ax.set_xticks(x_ticks, labels)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(bottom=0.24, top=0.78, left=0.10, right=0.98)
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def create_matrix_chart(
    matrices: dict[str, np.ndarray],
    ids: list[str],
    path: Path,
) -> None:
    vmax = max(float(matrix.max()) for matrix in matrices.values())
    fig, axes = plt.subplots(1, len(matrices), figsize=(10.2, 4.7), dpi=180, constrained_layout=True)
    fig.patch.set_facecolor("#F7F8FA")
    if len(matrices) == 1:
        axes = [axes]
    image = None
    for ax, (model_id, matrix) in zip(axes, matrices.items()):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        title = "EmbeddingGemma 300M" if model_id.startswith("embeddinggemma") else "BGE-small-en-v1.5"
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(range(len(ids)), ids)
        ax.set_yticks(range(len(ids)), ids)
        for row in range(len(ids)):
            for column in range(len(ids)):
                color = "white" if matrix[row, column] > vmax * 0.55 else "#172033"
                ax.text(column, row, f"{matrix[row, column]:.3f}", ha="center", va="center", fontsize=8, color=color)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    assert image is not None
    colorbar = fig.colorbar(image, ax=axes, shrink=0.82, pad=0.03)
    colorbar.set_label("Cosine distance")
    fig.suptitle("Pairwise response-distance matrices", fontsize=15, fontweight="bold")
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    experiment = json.loads(args.input.read_text(encoding="utf-8"))
    responses = experiment["responses"]
    ids = [str(row["id"]) for row in responses]
    topics = {str(row["id"]): str(row["topic"]) for row in responses}
    observed_same = {frozenset(pair) for pair in experiment["experiment"]["same_topic_pairs"]}

    pair_rows: list[dict[str, object]] = []
    metrics_rows: list[dict[str, object]] = []
    matrices: dict[str, np.ndarray] = {}

    for model_id, embedding_result in experiment["embeddings"].items():
        vectors = {key: np.asarray(value, dtype=np.float64) for key, value in embedding_result["vectors"].items()}
        distances: dict[frozenset[str], float] = {}
        matrix = np.zeros((len(ids), len(ids)), dtype=float)
        for i, j in itertools.combinations(range(len(ids)), 2):
            first, second = ids[i], ids[j]
            distance = cosine_distance(vectors[first], vectors[second])
            pair = frozenset((first, second))
            distances[pair] = distance
            matrix[i, j] = matrix[j, i] = distance
            pair_rows.append(
                {
                    "model_id": model_id,
                    "model_label": embedding_result["model"]["label"],
                    "response_a": first,
                    "response_b": second,
                    "topic_a": topics[first],
                    "topic_b": topics[second],
                    "pair_type": "same_topic" if pair in observed_same else "different_topic",
                    "cosine_distance": round(distance, 9),
                }
            )
        matrices[model_id] = matrix
        within = [value for pair, value in distances.items() if pair in observed_same]
        between = [value for pair, value in distances.items() if pair not in observed_same]
        correct, total, nn_accuracy = nearest_partner_accuracy(distances, topics, ids)
        all_values = [*within, *between]
        metrics_rows.append(
            {
                "model_id": model_id,
                "model_label": embedding_result["model"]["label"],
                "dimensions": len(next(iter(vectors.values()))),
                "all_pair_mean": round(float(np.mean(all_values)), 9),
                "all_pair_std": round(float(np.std(all_values, ddof=1)), 9),
                "all_pair_min": round(float(np.min(all_values)), 9),
                "all_pair_median": round(float(np.median(all_values)), 9),
                "all_pair_max": round(float(np.max(all_values)), 9),
                "same_topic_mean": round(float(np.mean(within)), 9),
                "same_topic_median": round(float(np.median(within)), 9),
                "different_topic_mean": round(float(np.mean(between)), 9),
                "different_topic_median": round(float(np.median(between)), 9),
                "raw_separation_gap": round(float(np.mean(between) - np.mean(within)), 9),
                "relative_separation_gap": round(relative_gap(within, between), 9),
                "standardized_separation_gap": round(standardized_gap(within, between), 9),
                "pairwise_auc": round(auc_separation(within, between), 9),
                "nearest_partner_correct": correct,
                "nearest_partner_total": total,
                "nearest_partner_accuracy": round(nn_accuracy, 9),
                "exact_randomization_p": round(exact_randomization_p_value(distances, observed_same, ids), 9),
            }
        )

    write_csv(
        args.output_dir / "pairwise_distances.csv",
        pair_rows,
        [
            "model_id",
            "model_label",
            "response_a",
            "response_b",
            "topic_a",
            "topic_b",
            "pair_type",
            "cosine_distance",
        ],
    )
    write_csv(args.output_dir / "model_metrics.csv", metrics_rows, list(metrics_rows[0].keys()))
    create_distribution_chart(pair_rows, args.output_dir / "pairwise_distance_distributions.png")
    create_matrix_chart(matrices, ids, args.output_dir / "pairwise_distance_matrices.png")

    summary = {
        "metric_definitions": {
            "cosine_distance": "1 - cosine similarity after L2 normalization",
            "same_topic_pairs": ["q1-q2", "q3-q4"],
            "different_topic_pairs": 8,
            "pairwise_auc": "Probability that a randomly selected different-topic pair has a larger distance than a randomly selected same-topic pair; ties count as 0.5.",
            "relative_separation_gap": "(different-topic mean - same-topic mean) / different-topic mean",
            "standardized_separation_gap": "Mean gap divided by the sample standard deviation of all ten pairwise distances.",
            "exact_randomization_p": "One-sided exact label-randomization p-value over all 15 partitions into two pairs and one singleton.",
        },
        "metrics": metrics_rows,
        "limitations": [
            "Only five generated responses and ten non-independent response pairs are analyzed.",
            "The controlled topic labels test local semantic discrimination, not universal embedding quality.",
            "Raw cosine-distance scales differ across model families; rank and normalized separation metrics are more comparable than raw means.",
        ],
    }
    (args.output_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
