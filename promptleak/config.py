# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Hyperparameters (paper Table 2) and simulation parameters.

Values marked PAPER are the pipeline hyperparameters listed in the paper. Values marked SIM are
parameters of the software simulation in this package (attack noise levels,
echo rates, etc.). They were fixed before any experiment was run and were not
tuned towards any target result.
"""
from dataclasses import dataclass, field, asdict


@dataclass
class Hyper:
    # ---- PAPER (Table 2) ----
    epsilon: float = 1.5            # per-prompt DP budget
    cell_size: int = 64             # K_c, candidate-cell size
    t_sch: float = 0.7              # schedule temperature
    tau_sigma: float = 0.35         # sensitivity threshold
    alpha: float = 0.7              # NER weight in Eq. 1
    beta: float = 0.3               # regex weight in Eq. 1
    l_frag: int = 24                # fragment target length (tokens)
    lambda_co: float = 0.5          # co-sensitivity penalty
    kl_tau0: float = 0.12           # KL threshold (initial)
    kl_ema: float = 0.05            # KL EMA rate
    monitor_window: int = 16        # W
    slot_percentile: float = 99.0   # constant-time slot = p99 decode latency

    # ---- enclave model (PAPER Sec. 5.1.3) ----
    secure_heap_mb: int = 64
    # LLaMA-3-8B KV bytes / token = 2 (K,V) * 32 layers * 8 kv-heads * 128 * 2 B (fp16)
    kv_bytes_per_token: int = 2 * 32 * 8 * 128 * 2
    max_new_tokens: int = 256

    # ---- SIM: proxy model / embeddings ----
    embed_dim: int = 64             # hashed char-n-gram embedding size (cells, DP utility)
    transfer_dim: int = 4096        # embedding width encrypted in Stage 3 (LLaMA-3-8B d)

    def as_dict(self):
        return asdict(self)


@dataclass
class SimParams:
    """Parameters of the simulated adversaries/runtime. SIM, fixed a priori."""
    echo_rate: float = 0.80          # P(output repeats a prompt token)  -> A-Sfx
    inversion_rate: float = 0.85     # P(LM inversion recovers the token the model saw) -> A-Inv
    kv_inversion_rate: float = 0.95  # P(KV inversion recovers a cached token) -> A-KV
    act_noise: float = 0.35          # Gaussian noise (rel. to embedding norm) for embedding probe -> A-Act
    tee_only_window_catch: float = 0.20  # TEE-only: P(Amem catches plaintext E while copied into TEE)
    timing_base_ms: float = 6.0      # natural per-token decode latency (mean)
    timing_noise_ms: float = 1.0     # std of natural latency
    timing_hit_gain_ms: float = 1.5  # prefix-cache hit speed-up (Song et al.)
    timing_repeats: int = 4          # probes per candidate
    timing_candidates: int = 64      # candidate dictionary size per slot
    rho_overrun: float = 0.01        # fraction of tokens exceeding the slot (cooled device, by construction)
    dp_logit_delta: float = 1e-5     # delta for Gaussian logit-noise baseline
    adapt_T: int = 16                # queries for the Table-5 A-Adapt column
    monitor_detect: float = None     # filled in from the measured KL monitor


DEFAULT = Hyper()
SIM = SimParams()
SEEDS = [42, 137, 271, 314, 1729]
