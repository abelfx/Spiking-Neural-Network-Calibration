"""Two-layer leaky integrate-and-fire network.

The recurrence matches Section 3: integrate, test against the threshold, then
soft-reset by subtracting the threshold. Beta and theta are scalars shared by
every neuron in a layer. Training updates only the synaptic weights and biases.
"""

from __future__ import annotations

import numpy as np

SURROGATE_GAMMA = 4.0
SMOOTH_K = 5.0


def hard_spike(u, theta, gamma=SURROGATE_GAMMA):
    s = (u >= theta).astype(np.float32)
    phi = 1.0 / (1.0 + gamma * np.abs(u - theta)) ** 2
    return s, phi.astype(np.float32)


def smooth_spike(u, theta, k=SMOOTH_K):
    x = np.clip(k * (u - theta), -40.0, 40.0)
    s = 1.0 / (1.0 + np.exp(-x))
    phi = (s * (1.0 - s) * k).astype(np.float32)
    return s.astype(np.float32), phi


def nll_from_counts(counts, labels):
    shifted = counts - counts.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    picked = probs[np.arange(labels.shape[0]), labels]
    loss = float(-np.log(np.clip(picked, 1e-12, None)).mean())
    grad = probs.astype(np.float32)
    grad[np.arange(labels.shape[0]), labels] -= 1.0
    grad /= labels.shape[0]
    return loss, grad


def forward_layer(current, beta, theta, spike_fn):
    batch, steps, width = current.shape
    membrane = np.empty((batch, steps, width), dtype=np.float32)
    spikes = np.empty((batch, steps, width), dtype=np.float32)
    phi = np.empty((batch, steps, width), dtype=np.float32)
    previous = np.zeros((batch, width), dtype=np.float32)
    for t in range(steps):
        u = beta * previous + current[:, t]
        s, ph = spike_fn(u, theta)
        previous = u - s * theta
        membrane[:, t] = u
        spikes[:, t] = s
        phi[:, t] = ph
    return membrane, spikes, phi


def backward_layer(downstream_ds, phi, spikes, beta, theta):
    """Return dL/dI for one layer. downstream_ds is dL/ds from later layers or the loss."""
    batch, steps, width = spikes.shape
    d_current = np.empty((batch, steps, width), dtype=np.float32)
    future = np.zeros((batch, width), dtype=np.float32)
    for t in range(steps - 1, -1, -1):
        g = future
        d_s = downstream_ds[:, t] - g * theta
        d_u = g + d_s * phi[:, t]
        d_current[:, t] = d_u
        future = d_u * beta
    return d_current


def forward_network(frames, weights, spike_fn):
    w1, b1, beta1, theta1, w2, b2, beta2, theta2 = weights
    current1 = frames @ w1 + b1
    _, spikes1, phi1 = forward_layer(current1, beta1, theta1, spike_fn)
    current2 = spikes1 @ w2 + b2
    _, spikes2, phi2 = forward_layer(current2, beta2, theta2, spike_fn)
    return spikes1, phi1, spikes2, phi2


def loss_and_grads(frames, labels, weights, spike_fn):
    w1, b1, beta1, theta1, w2, b2, beta2, theta2 = weights
    spikes1, phi1, spikes2, phi2 = forward_network(frames, weights, spike_fn)
    counts = spikes2.sum(axis=1)
    loss, d_counts = nll_from_counts(counts, labels)
    d_s2 = np.repeat(d_counts[:, None, :], frames.shape[1], axis=1)
    d_i2 = backward_layer(d_s2, phi2, spikes2, beta2, theta2)
    d_s1 = d_i2 @ w2.T
    current1 = frames @ w1 + b1
    # phi1 was computed from the same recurrence; recompute is unnecessary.
    d_i1 = backward_layer(d_s1, phi1, spikes1, beta1, theta1)
    batch = frames.shape[0]
    grad_w1 = np.einsum("bti,bth->ih", frames, d_i1, optimize=True)
    grad_b1 = d_i1.sum(axis=(0, 1))
    grad_w2 = np.einsum("bth,btc->hc", spikes1, d_i2, optimize=True)
    grad_b2 = d_i2.sum(axis=(0, 1))
    return loss, (grad_w1, grad_b1, grad_w2, grad_b2), counts


def run_from_current(current1, w2, b2, beta1, theta1, beta2, theta2, active_in):
    """Hard-spike recurrence from a precomputed first-layer current.

    current1 has shape (B, T, H). active_in has shape (B,) and counts input
    events that caused a nonzero contribution to that current. Beta and theta
    are scalars, one pair per layer.
    """
    batch, steps, hidden = current1.shape
    classes = w2.shape[1]
    u1 = np.zeros((batch, hidden), dtype=np.float32)
    u2 = np.zeros((batch, classes), dtype=np.float32)
    spike1 = np.zeros(batch, dtype=np.int64)
    out_counts = np.zeros((batch, classes), dtype=np.int64)
    for t in range(steps):
        u1 = beta1 * u1 + current1[:, t]
        s1 = u1 >= theta1
        u1 = u1 - s1.astype(np.float32) * theta1
        spike1 += s1.sum(axis=1)
        u2 = beta2 * u2 + s1.astype(np.float32) @ w2 + b2
        s2 = u2 >= theta2
        u2 = u2 - s2.astype(np.float32) * theta2
        out_counts += s2.astype(np.int64)
    pred = out_counts.argmax(axis=1)
    sop = int(active_in.sum() * hidden + spike1.sum() * classes)
    spikes = int(spike1.sum() + out_counts.sum())
    return spikes, pred, sop, out_counts


def predict_chunk(frames, weights):
    """Hard-spike evaluation. frames is float32 (B, T, Din)."""
    w1, b1, beta1, theta1, w2, b2, beta2, theta2 = weights
    current1 = frames @ w1 + b1
    active_in = np.count_nonzero(frames > 0.0, axis=2).sum(axis=1).astype(np.int64)
    return run_from_current(current1, w2, b2, beta1, theta1, beta2, theta2, active_in)


def init_weights(din, hidden, classes, rng, beta=0.8, theta=1.0):
    w1 = rng.normal(0.0, np.sqrt(2.0 / din), size=(din, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = rng.normal(0.0, np.sqrt(2.0 / hidden), size=(hidden, classes)).astype(np.float32)
    b2 = np.zeros(classes, dtype=np.float32)
    return (w1, b1, np.float32(beta), np.float32(theta), w2, b2, np.float32(beta), np.float32(theta))


def adam_train(frames, labels, weights, steps, lr, rng, batch_size=128, spike_fn=hard_spike, index=None):
    """Train weights only. Beta and theta stay at the values stored in `weights`.

    `index` selects the training rows. Frames outside that index are not read,
    so a validation split stored in the same array cannot leak into the update.
    """
    w1, b1, beta1, theta1, w2, b2, beta2, theta2 = weights
    moment = [
        np.zeros_like(w1),
        np.zeros_like(b1),
        np.zeros_like(w2),
        np.zeros_like(b2),
    ]
    velocity = [np.zeros_like(arr) for arr in moment]
    b1_state = 0.9
    b2_state = 0.999
    eps = 1e-8
    if index is None:
        index = np.arange(len(labels))
    n = len(index)
    order = np.arange(n)
    history = []
    step = 0
    for _epoch in range(steps):
        rng.shuffle(order)
        total = 0.0
        seen = 0
        for start in range(0, n, batch_size):
            step += 1
            chosen = index[order[start : start + batch_size]]
            xb = np.asarray(frames[chosen], dtype=np.float32)
            yb = labels[chosen]
            loss, grads, _ = loss_and_grads(
                xb, yb, (w1, b1, beta1, theta1, w2, b2, beta2, theta2), spike_fn
            )
            total += loss * len(chosen)
            seen += len(chosen)
            arrays = [w1, b1, w2, b2]
            for i, grad in enumerate(grads):
                moment[i] = b1_state * moment[i] + (1.0 - b1_state) * grad
                velocity[i] = b2_state * velocity[i] + (1.0 - b2_state) * (grad * grad)
                mhat = moment[i] / (1.0 - b1_state**step)
                vhat = velocity[i] / (1.0 - b2_state**step)
                arrays[i] -= lr * mhat / (np.sqrt(vhat) + eps)
            w1, b1, w2, b2 = arrays
        history.append(total / seen)
    return (w1, b1, beta1, theta1, w2, b2, beta2, theta2), history
