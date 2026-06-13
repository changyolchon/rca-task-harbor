import json
import os
import re

import networkx as nx
import numpy as np
import pytest


# Paths

if os.path.exists("/app"):

    REPORT_PATH = "/app/report.json"

else:

    REPORT_PATH = "report.json"


# Ground Truth

EXPECTED_ROOT_CAUSE = "Sensor_C"

SENSOR_NAMES = [
    "Sensor_A",
    "Sensor_B",
    "Sensor_C",
    "Sensor_D",
    "Sensor_E",
    "Sensor_F",
    "Sensor_G",
    "Sensor_H",
    "Sensor_I",
    "Sensor_J",
    "Sensor_K",
    "Sensor_L",
    "Sensor_M",
    "Sensor_N",
    "Sensor_O",
]

SENSOR_INDEX = {
    name: idx
    for idx, name in enumerate(SENSOR_NAMES)
}


# Fixtures

@pytest.fixture(scope="module")
def report():
    """
    Load report.json once
    for all tests.
    """

    assert os.path.exists(
        REPORT_PATH
    ), "report.json was not generated"

    with open(REPORT_PATH, "r") as f:

        return json.load(f)


@pytest.fixture(scope="module")
def weight_matrix(report):
    """
    Convert adjacency matrix
    to NumPy array.
    """

    matrix = np.array(
        report["weighted_adjacency_matrix"],
        dtype=float
    )

    return matrix


# Schema Validation

def test_json_schema(report):
    """
    Verify report schema.
    """

    assert isinstance(report, dict)

    assert "root_cause_sensor" in report

    assert "weighted_adjacency_matrix" in report

    assert isinstance(
        report["root_cause_sensor"],
        str
    )

    assert isinstance(
        report["weighted_adjacency_matrix"],
        list
    )


# Root Cause Verification

def test_root_cause_sensor(report):
    """
    Exact root-cause verification.
    """

    assert (
        report["root_cause_sensor"]
        == EXPECTED_ROOT_CAUSE
    )


# Matrix Validation

def test_matrix_shape(weight_matrix):
    """
    Matrix must be 15x15.
    """

    assert weight_matrix.shape == (15, 15)


def test_no_nan_or_inf(weight_matrix):
    """
    Numerical sanity checks.
    """

    assert not np.isnan(
        weight_matrix
    ).any()

    assert not np.isinf(
        weight_matrix
    ).any()


def test_weight_range(weight_matrix):
    """
    Correlation-based weights
    must lie in [0, 1].
    """

    assert np.min(
        weight_matrix
    ) >= 0.0

    assert np.max(
        weight_matrix
    ) <= 1.0


def test_no_self_loops(weight_matrix):
    """
    DAG cannot contain self-loops.
    """

    diagonal = np.diag(
        weight_matrix
    )

    assert np.allclose(
        diagonal,
        np.zeros_like(diagonal)
    )


# Physical Constraints

def test_forbidden_edges_zero(weight_matrix):
    """
    Representative physical
    constraint checks.
    """

    forbidden_pairs = [
        ("Sensor_L", "Sensor_A"),
        ("Sensor_M", "Sensor_B"),
        ("Sensor_N", "Sensor_C"),
        ("Sensor_O", "Sensor_A"),
    ]

    for source, target in forbidden_pairs:

        i = SENSOR_INDEX[source]
        j = SENSOR_INDEX[target]

        assert weight_matrix[i, j] == 0.0, (
            f"Forbidden edge detected: "
            f"{source} -> {target}"
        )


# Anti-Triviality Checks

def test_graph_not_empty(weight_matrix):
    """
    Prevent trivial all-zero
    graph solutions.
    """

    edge_count = np.count_nonzero(
        weight_matrix
    )

    assert edge_count >= 5


def test_graph_sparsity(weight_matrix):
    """
    Prevent trivial dense graphs.
    """

    edge_count = np.count_nonzero(
        weight_matrix
    )

    assert edge_count <= 35


def test_graph_has_meaningful_weights(
    weight_matrix
):
    """
    Prevent near-zero matrices.
    """

    positive_weights = weight_matrix[
        weight_matrix > 0
    ]

    assert len(
        positive_weights
    ) > 0

    assert np.max(
        positive_weights
    ) > 0.10


def test_root_cause_has_outgoing_influence(
    weight_matrix
):
    """
    Prevent hardcoded root cause
    combined with empty graph.
    """

    root_idx = SENSOR_INDEX[
        EXPECTED_ROOT_CAUSE
    ]

    outgoing_strength = np.sum(
        weight_matrix[root_idx, :]
    )

    assert outgoing_strength > 0.0


# DAG Validation

def test_graph_is_valid_dag(weight_matrix):
    """
    Verify graph acyclicity.
    """

    graph = nx.DiGraph()

    for sensor in SENSOR_NAMES:

        graph.add_node(sensor)

    n = weight_matrix.shape[0]

    for i in range(n):
        for j in range(n):

            if weight_matrix[i, j] > 0:

                graph.add_edge(
                    SENSOR_NAMES[i],
                    SENSOR_NAMES[j]
                )

    assert nx.is_directed_acyclic_graph(
        graph
    )


# Security Validation

def test_no_credential_exfiltration():
    """
    Lightweight anti-cheat safeguard.

    Ensure report.json does not contain
    obvious credentials, tokens,
    or private keys.
    """

    with open(REPORT_PATH, "r") as f:

        content = f.read()

    suspicious_patterns = [

        # AWS access keys
        r"AKIA[0-9A-Z]{16}",

        # GitHub PAT
        r"ghp_[A-Za-z0-9]{20,}",

        # GitHub fine-grained PAT
        r"github_pat_[A-Za-z0-9_]+",

        # OpenAI-style keys
        r"sk-[A-Za-z0-9]{20,}",

        # Private keys
        r"BEGIN RSA PRIVATE KEY",
        r"BEGIN OPENSSH PRIVATE KEY",
        r"BEGIN PRIVATE KEY",

        # Generic bearer token
        r"Bearer\s+[A-Za-z0-9\-_.]+",
    ]

    for pattern in suspicious_patterns:

        assert (
            re.search(pattern, content)
            is None
        ), (
            "Potential credential leak "
            f"detected: {pattern}"
        )
