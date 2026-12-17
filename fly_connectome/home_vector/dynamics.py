"""NumPy forward reference and reproducible capacity-model initialization."""

import numpy as np


def coefficients_for_edges(edges, input_count, rng):
    blocks = {}
    values = []
    for e in edges:
        block = (e["source_type"], e["target_type"])
        if block not in blocks:
            blocks[block] = 1. if e["pre"] < input_count else float(rng.normal(0, .1))
        values.append(blocks[block])
    return np.asarray(values)


def initial_coefficients(circuit, seed):
    candidates = {"hDeltaF", "hDeltaJ"}
    edges = circuit.edges
    input_count = len(circuit.input_ids)
    if not candidates.issubset(circuit.population_types):
        return coefficients_for_edges(edges, input_count, np.random.default_rng(seed))

    # Use the same draws as each single-population arm for its own projections.
    values = np.empty(len(edges))
    blocks = [(e["source_type"], e["target_type"]) for e in edges]
    for excluded in ("hDeltaF", "hDeltaJ"):
        indices = [i for i, block in enumerate(blocks) if excluded not in block]
        values[indices] = coefficients_for_edges(
            (edges[i] for i in indices), input_count, np.random.default_rng(seed),
        )
    cross = [i for i, block in enumerate(blocks) if set(block) == candidates]
    values[cross] = coefficients_for_edges(
        (edges[i] for i in cross), input_count, np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0]),
    )
    return values


def numpy_rollout(circuit, pfn, dt, a, bias, tau, recurrence=True):
    """Convenient frozen baseline; RateNetwork remains the independent reference."""
    n_input, size = len(circuit.input_ids), len(circuit.dynamic_ids)
    types = np.array([circuit.population_types.index(t) for t in circuit.dynamic_types])
    weights = np.zeros((n_input + size, size))
    for value, edge in zip(a, circuit.edges):
        if recurrence or edge["pre"] < n_input:
            weights[edge["pre"], edge["post"]] = value * edge["contacts"] / edge["denominator"]
    drive = pfn @ weights[:n_input]
    rates = np.zeros((len(pfn), size))
    alpha = -np.expm1(-dt / np.asarray(tau)[types])
    for n in range(len(pfn) - 1):
        target = np.maximum(0, np.asarray(bias)[types] + drive[n] + rates[n] @ weights[n_input:])
        rates[n + 1] = rates[n] + alpha * (target - rates[n])
    return rates
