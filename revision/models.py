"""Cost models. Footprint: E(m, t) = distinct experts per layer. Step time: T of one target verify."""
import numpy as np
from scipy.optimize import least_squares

N_EXPERTS, TOP_K, LAYERS = 32, 4, 24
# gate + up + down, 2880x2880 each. SGLang's `triton` MoE backend expands MXFP4 to bf16 at load
# (layers/quantization/mxfp4.py); only `triton_kernel` keeps 4-bit weights.
EXPERT_BYTES = 3 * 2880 * 2880 * 2


def bandwidth_ms_per_expert(gb_per_s=696.0, expert_bytes=EXPERT_BYTES):
    """Predicted extra ms per additional distinct expert in one layer, if memory-bound."""
    return expert_bytes / (gb_per_s * 1e9) * 1e3


def e_iid(m, n=N_EXPERTS, k=TOP_K):
    """Uniform independent routing (the MoESD form). No fitted parameter."""
    return n * (1 - (1 - k / n) ** np.asarray(m, float))


def _sat(p, m, t):
    a, alpha, beta = p
    return N_EXPERTS * (1 - np.exp(-np.exp(a) * m ** alpha * t ** beta))


def fit_footprint(m, t, e, use_tree=True):
    """Returns predict(m, t). use_tree=False fixes beta=0 (token count only)."""
    m, t, e = (np.asarray(v, float) for v in (m, t, e))
    full = lambda q: q if use_tree else np.array([q[0], q[1], 0.0])
    q0 = np.array([-2.0, 0.8, 0.0])[: 3 if use_tree else 2]
    q = least_squares(lambda q: _sat(full(q), m, t) - e, q0, loss="soft_l1").x
    return lambda mm, tt: _sat(full(q), np.asarray(mm, float), np.asarray(tt, float))


def fit_linear(features, y):
    X = np.column_stack([np.ones(len(y)), *features])
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    return lambda feats: np.column_stack([np.ones(len(feats[0])), *feats]) @ w
