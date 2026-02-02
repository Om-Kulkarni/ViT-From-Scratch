from omegaconf import OmegaConf
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


def load_trials(yaml_path: str):
    """Loads optimization trials from a YAML file."""
    # OmegaConf loads yaml nicely and supports dot access
    data = OmegaConf.load(str(yaml_path))

    trials = []
    for sol in data.solutions:
        # Hydra Optuna returns values in order of objective invocation
        # train_search.py returns: return final_val_acc, latency_ms
        # So values[0] is Accuracy, values[1] is Latency
        acc = sol["values"][0]
        lat = sol["values"][1]
        params = sol.params
        trials.append({"accuracy": acc, "latency": lat, "params": params})

    return trials


def is_pareto_efficient(costs, return_mask=True):
    """
    Find the pareto-efficient points
    :param costs: An (n_points, n_costs) array
    :param return_mask: True to return a boolean mask, False to return indices
    :return: An array of indices of pareto-efficient points.
        If return_mask is True, this will be an (n_points, ) boolean array
        Otherwise it will be a (n_efficient_points, ) integer array of indices.
    """
    is_efficient = np.arange(costs.shape[0])
    n_points = costs.shape[0]
    next_point_index = 0  # Next index in the is_efficient array to search for
    while next_point_index < len(costs):
        nondominated_point_mask = np.any(costs < costs[next_point_index], axis=1)
        nondominated_point_mask[next_point_index] = True
        is_efficient = is_efficient[nondominated_point_mask]  # Remove dominated points
        costs = costs[nondominated_point_mask]
        next_point_index = np.sum(nondominated_point_mask[:next_point_index]) + 1

    if return_mask:
        is_efficient_mask = np.zeros(n_points, dtype=bool)
        is_efficient_mask[is_efficient] = True
        return is_efficient_mask
    else:
        return is_efficient


def plot_pareto(trials):
    """Plots the Pareto frontier."""
    accuracies = np.array([t["accuracy"] for t in trials])
    latencies = np.array([t["latency"] for t in trials])

    # We want to Maximize Accuracy and Minimize Latency.
    # Pareto utility expects minimization for all objectives.
    # So we negate Accuracy -> Minimize (-Accuracy)
    # Latency is already to be minimized -> Minimize (Latency)

    costs = np.stack([-accuracies, latencies], axis=1)
    mask = is_pareto_efficient(costs, return_mask=True)

    pareto_acc = accuracies[mask]
    pareto_lat = latencies[mask]

    # Sort for plotting the line
    sorted_indices = np.argsort(pareto_lat)
    sorted_pareto_acc = pareto_acc[sorted_indices]
    sorted_pareto_lat = pareto_lat[sorted_indices]

    plt.figure(figsize=(10, 6))

    # Scatter all points
    plt.scatter(latencies, accuracies, color="blue", alpha=0.5, label="Trials")

    # Plot Pareto Frontier
    plt.plot(
        sorted_pareto_lat,
        sorted_pareto_acc,
        color="red",
        linestyle="-",
        linewidth=2,
        label="Pareto Frontier",
    )
    plt.scatter(sorted_pareto_lat, sorted_pareto_acc, color="red", s=50)

    # Simple heuristic for "Knee" point: Closest to top-left (Max Acc, Min Lat)
    # Ideally, normalize both dimensions to 0-1 and find min distance to (0, 1)

    norm_acc = (accuracies - accuracies.min()) / (accuracies.max() - accuracies.min())
    norm_lat = (latencies - latencies.min()) / (latencies.max() - latencies.min())

    # We want max norm_acc (1) and min norm_lat (0) -> distance to (0, 1)
    # Wait, lat on X: 0 is left. Acc on Y: 1 is top. So distance to (min_lat_norm, max_acc_norm) = (0, 1)

    # Check for division by zero if all points identical
    if np.isnan(norm_acc).any():
        norm_acc = np.zeros_like(accuracies)
    if np.isnan(norm_lat).any():
        norm_lat = np.zeros_like(latencies)

    distances = np.sqrt((norm_lat - 0) ** 2 + (norm_acc - 1) ** 2)
    # Filter only pareto points
    pareto_indices = np.where(mask)[0]

    # Find knee within pareto set
    best_idx_in_pareto = np.argmin(distances[mask])
    best_original_idx = pareto_indices[best_idx_in_pareto]

    knee_acc = accuracies[best_original_idx]
    knee_lat = latencies[best_original_idx]

    # Circle the knee
    plt.plot(
        knee_lat,
        knee_acc,
        "o",
        ms=15,
        mec="black",
        mfc="none",
        mew=2,
        label="Selected Model",
    )

    plt.xlabel("Inference Latency (ms) [Lower is better]")
    plt.ylabel("Validation Accuracy (%) [Higher is better]")
    plt.title("Accuracy vs. Latency Optimization")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Add caption
    plt.figtext(
        0.5,
        0.01,
        "The Pareto Frontier: Models on the red line represent the optimal trade-off.\nWe chose the model at the 'knee' of the curve.",
        wrap=True,
        horizontalalignment="center",
        fontsize=10,
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])  # Make room for caption
    output_path = Path("visualizations/pareto_frontier.png")
    plt.savefig(output_path, dpi=300)
    log.info(f"Saved Pareto plot to {output_path}")


def find_latest_multirun():
    """Finds the latest optimization_results.yaml."""
    base_dir = Path("multirun")
    if not base_dir.exists():
        return None

    # Sort by date
    dates = sorted(
        [d for d in base_dir.iterdir() if d.is_dir()],
        key=lambda x: x.name,
        reverse=True,
    )
    for date_dir in dates:
        # Sort by time
        times = sorted(
            [t for t in date_dir.iterdir() if t.is_dir()],
            key=lambda x: x.name,
            reverse=True,
        )
        for time_dir in times:
            yaml_file = time_dir / "optimization_results.yaml"
            if yaml_file.exists():
                return yaml_file
    return None


if __name__ == "__main__":
    trials_file = find_latest_multirun()
    if trials_file:
        log.info(f"Found trials file: {trials_file}")
        trials = load_trials(trials_file)
        plot_pareto(trials)
    else:
        log.error("No optimization_results.yaml found in multirun/")
