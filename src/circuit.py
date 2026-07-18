"""PennyLane four-qubit VQC and finite-shot cost functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


def select_device(requested: str | None, cfg: dict[str, Any]) -> str:
    """Select the first available PennyLane device."""
    priorities = [requested] if requested else list(cfg["circuit"]["device_priority"])
    if not cfg["circuit"].get("allow_gpu", True):
        priorities = [p for p in priorities if p != "lightning.gpu"]
    priorities = [p for p in priorities if p]
    for name in priorities:
        try:
            dev = qml.device(name, wires=cfg["circuit"]["n_qubits"], shots=cfg["training"]["base_shots"])
            _ = dev.name
            return str(name)
        except Exception:
            continue
    return "default.qubit"


def init_weights(depth: int, seed: int, cfg: dict[str, Any]) -> np.ndarray:
    """Initialize VQC weights with Normal(0, 0.10)."""
    rng = np.random.default_rng(seed)
    shape = (depth, cfg["circuit"]["n_qubits"], 2)
    return rng.normal(cfg["circuit"]["init_mean"], cfg["circuit"]["init_std"], size=shape)


def encode_features(x: Any) -> list[Any]:
    """Repeat two input angles over four qubits."""
    return [x[0], x[1], x[0], x[1]]


def variational_circuit(x: Any, weights: Any, n_qubits: int) -> Any:
    """Apply feature encoding, variational layers and return Z expectation."""
    encoded = encode_features(x)
    for wire in range(n_qubits):
        qml.RY(encoded[wire], wires=wire)
    for layer in range(weights.shape[0]):
        for wire in range(n_qubits):
            qml.RY(weights[layer, wire, 0], wires=wire)
            qml.RZ(weights[layer, wire, 1], wires=wire)
        for control, target in [(0, 1), (1, 2), (2, 3), (3, 0)]:
            qml.CNOT(wires=[control, target])
    return qml.expval(qml.PauliZ(0))


def binary_cross_entropy(y_true: Any, probs: Any, eps: float = 1e-7) -> Any:
    """Binary cross-entropy for probability predictions."""
    probs = pnp.clip(probs, eps, 1.0 - eps)
    return -pnp.mean(y_true * pnp.log(probs) + (1.0 - y_true) * pnp.log(1.0 - probs))


@dataclass
class VQCModel:
    """Finite-shot VQC model with cached QNodes per shot count."""

    device_name: str
    n_qubits: int
    qnodes: dict[int, Callable[..., Any]]

    @classmethod
    def create(cls, device_name: str, n_qubits: int) -> "VQCModel":
        return cls(device_name=device_name, n_qubits=n_qubits, qnodes={})

    def qnode(self, shots: int) -> Callable[..., Any]:
        """Return a cached QNode for the requested shot count."""
        if shots not in self.qnodes:
            dev = qml.device(self.device_name, wires=self.n_qubits, shots=int(shots))

            @qml.qnode(dev, interface="autograd", diff_method="parameter-shift")
            def circuit(x: Any, weights: Any) -> Any:
                return variational_circuit(x, weights, self.n_qubits)

            self.qnodes[int(shots)] = circuit
        return self.qnodes[int(shots)]

    def probabilities(self, x: np.ndarray, weights: np.ndarray, shots: int) -> np.ndarray:
        """Predict class-one probabilities for a batch."""
        circuit = self.qnode(shots)
        w = pnp.array(weights, requires_grad=False)
        probs = []
        for row in x:
            expval = circuit(pnp.array(row, requires_grad=False), w)
            probs.append(pnp.clip((1.0 + expval) / 2.0, 1e-7, 1.0 - 1e-7))
        return np.asarray(probs, dtype=float)

    def loss(self, weights: Any, x_batch: np.ndarray, y_batch: np.ndarray, shots: int) -> Any:
        """Finite-shot mini-batch BCE loss."""
        circuit = self.qnode(shots)
        probs = []
        for row in x_batch:
            expval = circuit(pnp.array(row, requires_grad=False), weights)
            probs.append(pnp.clip((1.0 + expval) / 2.0, 1e-7, 1.0 - 1e-7))
        return binary_cross_entropy(pnp.array(y_batch, requires_grad=False), pnp.stack(probs))

    def gradient(self, weights: np.ndarray, x_batch: np.ndarray, y_batch: np.ndarray, shots: int) -> tuple[np.ndarray, float]:
        """Compute a parameter-shift gradient and loss value."""
        w = pnp.array(weights, requires_grad=True)
        loss_fn = lambda ww: self.loss(ww, x_batch, y_batch, shots)
        value = loss_fn(w)
        grad = qml.grad(loss_fn)(w)
        grad_arr = np.asarray(grad, dtype=float)
        return grad_arr, float(value)


def estimate_epoch_cost(n_samples_train: int, n_samples_val: int, batch_size: int, n_params: int, shots: int) -> dict[str, int]:
    """Estimate QNode calls and circuit executions for one epoch."""
    grad_calls = batch_size * (2 * n_params + 1)
    eval_calls = n_samples_train + n_samples_val
    qnode_calls = grad_calls + eval_calls
    return {
        "qnode_calls": int(qnode_calls),
        "circuit_executions": int(qnode_calls),
        "shots": int(qnode_calls * shots),
    }
