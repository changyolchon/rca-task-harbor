import os
import json

import numpy as np
import pandas as pd

from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import (
    BackgroundKnowledge
)


# Background Knowledge

def build_background_knowledge(
    cg_nodes,
    constraints
):
    """
    Build BackgroundKnowledge using
    native causal-learn node instances.

    Fresh GraphNode objects are sometimes
    ignored internally by causal-learn.
    """

    bk = BackgroundKnowledge()

    node_map = {
        node.get_name(): node
        for node in cg_nodes
    }

    forbidden_edges = constraints.get(
        "forbidden_edges",
        []
    )

    for source, target in forbidden_edges:

        if (
            source in node_map
            and target in node_map
        ):

            bk.add_forbidden_by_node(
                node_map[source],
                node_map[target]
            )

    return bk


# PC Causal Discovery

def discover_causal_graph(
    baseline_data,
    sensor_names,
    background_knowledge
):
    """
    Run constrained PC algorithm
    on baseline-only telemetry.
    """

    return pc(
        baseline_data,
        alpha=0.05,
        indep_test="fisherz",
        node_names=sensor_names,
        background_knowledge=background_knowledge,
        show_progress=False
    )


# DAG Extraction

def build_adjacency_matrix(
    cg,
    sensor_names,
    constraints
):
    """
    Extract directed edges from
    causal-learn graph representation.

    causal-learn convention:

    i -> j

    graph[i,j] = -1
    graph[j,i] = 1
    """

    n_sensors = len(sensor_names)

    adjacency = np.zeros(
        (n_sensors, n_sensors),
        dtype=float
    )

    for i in range(n_sensors):
        for j in range(n_sensors):

            if i == j:
                continue

            edge_ij = cg.G.graph[i, j]
            edge_ji = cg.G.graph[j, i]

            if (
                edge_ij == -1
                and edge_ji == 1
            ):

                adjacency[i, j] = 1.0

    # --------------------------------------------------------
    # Safety pass:
    # force-remove forbidden edges
    # even if causal-learn leaves them
    # --------------------------------------------------------

    forbidden_edges = constraints.get(
        "forbidden_edges",
        []
    )

    name_to_idx = {
        name: idx
        for idx, name in enumerate(sensor_names)
    }

    for source, target in forbidden_edges:

        if (
            source in name_to_idx
            and target in name_to_idx
        ):

            i = name_to_idx[source]
            j = name_to_idx[target]

            adjacency[i, j] = 0.0

    return adjacency


# Dynamic Weighting

def compute_dynamic_weights(
    adjacency_matrix,
    anomaly_data
):
    """
    Weight definition:

    abs(
        corr(
            source[t-1],
            target[t]
        )
    )
    """

    n_sensors = adjacency_matrix.shape[0]

    weights = np.zeros_like(
        adjacency_matrix,
        dtype=float
    )

    for i in range(n_sensors):
        for j in range(n_sensors):

            if adjacency_matrix[i, j] == 0:
                continue

            source_series = anomaly_data[:-1, i]
            target_series = anomaly_data[1:, j]

            source_std = np.std(
                source_series
            )

            target_std = np.std(
                target_series
            )

            if (
                np.isclose(source_std, 0)
                or np.isclose(target_std, 0)
            ):
                continue

            corr_matrix = np.corrcoef(
                source_series,
                target_series
            )

            corr_value = float(
                corr_matrix[0, 1]
            )

            if not np.isnan(corr_value):

                weights[i, j] = abs(
                    corr_value
                )

    return weights


# Reverse PageRank

def reverse_pagerank(
    weights_matrix,
    damping=0.85,
    tol=1e-6,
    max_iter=1000
):
    """
    Reverse PageRank.

    Probability flow propagates
    from downstream symptoms
    toward upstream causes.
    """

    n = weights_matrix.shape[0]

    reversed_matrix = weights_matrix.T

    row_sums = reversed_matrix.sum(
        axis=1
    )

    transition = np.zeros_like(
        reversed_matrix,
        dtype=float
    )

    for i in range(n):

        if np.isclose(
            row_sums[i],
            0
        ):

            transition[i, :] = (
                1.0 / n
            )

        else:

            transition[i, :] = (
                reversed_matrix[i, :]
                / row_sums[i]
            )

    scores = np.ones(n) / n

    for _ in range(max_iter):

        previous_scores = scores.copy()

        scores = (
            damping
            * transition.T.dot(scores)
            + (1.0 - damping) / n
        )

        delta = np.sum(
            np.abs(
                scores
                - previous_scores
            )
        )

        if delta < tol:
            break

    return scores


# Paths

def resolve_paths():
    """
    Harbor paths with local fallback.
    """

    if os.path.exists("/app"):

        return (
            "/app/data/sensor_telemetry.csv",
            "/app/data/domain_constraints.json",
            "/app/report.json"
        )

    return (
        "data/sensor_telemetry.csv",
        "data/domain_constraints.json",
        "report.json"
    )


# Main

def main():

    (
        csv_path,
        constraints_path,
        report_path
    ) = resolve_paths()

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Missing telemetry file: {csv_path}"
        )

    if not os.path.exists(constraints_path):
        raise FileNotFoundError(
            f"Missing constraints file: "
            f"{constraints_path}"
        )

    # Load telemetry

    df = pd.read_csv(csv_path)

    # Deterministic ordering required
    # for adjacency matrix export
    sensor_names = sorted(
        df.columns.tolist()
    )

    df = df[sensor_names]

    data = df.to_numpy(
        dtype=np.float64
    )

    # Segmentation

    baseline_data = data[:45000]

    anomaly_data = data[
        45000:50000
    ]

    # Constraints

    with open(
        constraints_path,
        "r"
    ) as f:

        constraints = json.load(f)

    # --------------------------------------------------------
    # Dummy initialization
    #
    # causal-learn internally binds
    # BackgroundKnowledge to exact
    # node instances.
    # --------------------------------------------------------

    dummy_cg = pc(
        baseline_data[:200],
        alpha=0.05,
        indep_test="fisherz",
        node_names=sensor_names,
        show_progress=False
    )

    # Background knowledge

    background_knowledge = (
        build_background_knowledge(
            dummy_cg.G.get_nodes(),
            constraints
        )
    )

    # PC discovery

    causal_graph = (
        discover_causal_graph(
            baseline_data,
            sensor_names,
            background_knowledge
        )
    )

    # DAG extraction

    adjacency_matrix = (
        build_adjacency_matrix(
            causal_graph,
            sensor_names,
            constraints
        )
    )

    # Dynamic weights

    weights_matrix = (
        compute_dynamic_weights(
            adjacency_matrix,
            anomaly_data
        )
    )

    # Reverse PageRank

    scores = reverse_pagerank(
        weights_matrix
    )

    root_idx = int(
        np.argmax(scores)
    )

    root_cause_sensor = (
        sensor_names[root_idx]
    )

    print(
        f"Identified root cause: "
        f"{root_cause_sensor}"
    )

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    report = {
        "root_cause_sensor":
            root_cause_sensor,

        "weighted_adjacency_matrix":
            np.round(
                weights_matrix,
                4
            ).tolist()
    }

    with open(
        report_path,
        "w"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    print(
        f"Saved report to: "
        f"{report_path}"
    )


if __name__ == "__main__":
    main()
