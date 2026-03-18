import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


DEFAULT_DISTANCES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
RADIUS = 4.0
WIDTH = 6.0
POINTS_PER_CLASS = 200
RANDOM_STATE = 42


def distance_slug(distance: float) -> str:
    text = f"{distance:.2f}".rstrip("0").rstrip(".")
    return text.replace("-", "neg_").replace(".", "_") or "0"


def generate_dataset(
    points_per_class: int,
    distance: float,
    radius: float = RADIUS,
    width: float = WIDTH,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = np.zeros(points_per_class)
    y1 = np.zeros(points_per_class)
    x2 = np.zeros(points_per_class)
    y2 = np.zeros(points_per_class)

    for i in range(points_per_class):
        angle = rng.random() * math.pi
        x1[i] = math.sqrt(rng.random()) * math.cos(angle) * (width / 2) + (
            (-(radius + width / 2) if rng.random() < 0.5 else (radius + width / 2))
            * math.cos(angle)
        )
        y1[i] = math.sqrt(rng.random()) * math.sin(angle) * width + (
            radius * math.sin(angle)
        ) - distance

        angle = rng.random() * math.pi + math.pi
        x2[i] = (radius + width / 2) + math.sqrt(rng.random()) * math.cos(angle) * (
            width / 2
        ) + ((-(radius + width / 2)) if rng.random() < 0.5 else (radius + width / 2)) * math.cos(angle)
        y2[i] = -(
            math.sqrt(rng.random()) * math.sin(angle) * (-width)
            + (-radius * math.sin(angle))
        ) + distance

    red_points = np.column_stack([x1, y1])
    blue_points = np.column_stack([x2, y2])
    x = np.vstack([red_points, blue_points])
    y = np.concatenate(
        [
            np.zeros(points_per_class, dtype=int),
            np.ones(points_per_class, dtype=int),
        ]
    )
    return x, y


def save_dataset_csv(x: np.ndarray, y: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["x1", "x2", "label", "class_name"])
        for (feature_1, feature_2), label in zip(x, y):
            writer.writerow(
                [
                    f"{feature_1:.6f}",
                    f"{feature_2:.6f}",
                    int(label),
                    "rojo" if label == 0 else "azul",
                ]
            )


def plot_decision_boundary(
    model: GaussianNB,
    x: np.ndarray,
    y: np.ndarray,
    accuracy: float,
    distance: float,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    padding = 1.5
    x_min, x_max = x[:, 0].min() - padding, x[:, 0].max() + padding
    y_min, y_max = x[:, 1].min() - padding, x[:, 1].max() + padding
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 400),
        np.linspace(y_min, y_max, 400),
    )
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    prediction = model.predict(grid).reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, prediction, alpha=0.25, levels=[-0.5, 0.5, 1.5], cmap="coolwarm")
    plt.scatter(x[y == 0, 0], x[y == 0, 1], c="#d62728", edgecolors="k", label="Rojo")
    plt.scatter(x[y == 1, 0], x[y == 1, 1], c="#1f77b4", edgecolors="k", label="Azul")
    plt.title(
        f"GaussianNB | distancia={distance:.2f} | accuracy={accuracy:.4f}",
        fontsize=12,
    )
    plt.xlabel("Caracteristica 1")
    plt.ylabel("Caracteristica 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_accuracy(results: list[dict[str, float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    distances = [item["distance"] for item in results]
    accuracies = [item["accuracy"] for item in results]

    plt.figure(figsize=(8, 4.5))
    plt.plot(distances, accuracies, marker="o", linewidth=2, color="#2c7fb8")
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.xlabel("Distancia entre clases")
    plt.ylabel("Accuracy")
    plt.title("Accuracy de GaussianNB segun la separacion entre el conjunto rojo y azul")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def write_summary(results: list[dict[str, float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["distance", "train_size", "test_size", "accuracy"])
        for item in results:
            writer.writerow(
                [
                    f"{item['distance']:.2f}",
                    int(item["train_size"]),
                    int(item["test_size"]),
                    f"{item['accuracy']:.6f}",
                ]
            )


def run_experiment(distances: list[float], output_dir: Path) -> list[dict[str, float]]:
    results = []

    for distance in distances:
        x, y = generate_dataset(
            points_per_class=POINTS_PER_CLASS,
            distance=distance,
            seed=RANDOM_STATE,
        )
        save_dataset_csv(
            x,
            y,
            output_dir / "datasets" / f"dataset_distance_{distance_slug(distance)}.csv",
        )

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.30,
            stratify=y,
            random_state=RANDOM_STATE,
        )

        model = GaussianNB()
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        accuracy = accuracy_score(y_test, y_pred)

        plot_decision_boundary(
            model=model,
            x=x,
            y=y,
            accuracy=accuracy,
            distance=distance,
            output_path=output_dir / "boundaries" / f"boundary_distance_{distance_slug(distance)}.png",
        )

        result = {
            "distance": distance,
            "train_size": float(len(x_train)),
            "test_size": float(len(x_test)),
            "accuracy": float(accuracy),
        }
        results.append(result)

    plot_accuracy(results, output_dir / "accuracy_vs_distance.png")
    write_summary(results, output_dir / "summary.csv")
    return results


def print_results(results: list[dict[str, float]]) -> None:
    header = f"{'distancia':>10} {'train':>8} {'test':>8} {'accuracy':>10}"
    print(header)
    print("-" * len(header))
    for item in results:
        print(
            f"{item['distance']:>10.2f} "
            f"{int(item['train_size']):>8} "
            f"{int(item['test_size']):>8} "
            f"{item['accuracy']:>10.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrenamiento y evaluacion de GaussianNB con diferentes distancias."
    )
    parser.add_argument(
        "--distances",
        nargs="+",
        type=float,
        default=DEFAULT_DISTANCES,
        help="Lista de distancias entre el conjunto rojo y azul.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directorio donde se guardan datasets, resumen y graficas.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_experiment(args.distances, args.output_dir)
    print_results(results)


if __name__ == "__main__":
    main()
