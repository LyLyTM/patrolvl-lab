"""patrolvl-lab: exact-arithmetic audit of PATROL-VL headline numbers.

Source abstract only: arXiv:2612.44094 (Yan, Jie, Ye, Wang; submitted
28 Dec 2026). This lab does not reproduce the original system or datasets;
it formalises what the published numbers imply, bound, or leave open.
"""
from fractions import Fraction
import math

# --- Published headline numbers (abstract) ---
ANCHOR_PERIOD_S = 5                 # semantic anchor refresh, seconds (0.2 Hz)
MOTION_HZ = 1                       # motion potential rate
MOTION_PARAMS = 6_816               # convolutional motion potential parameters
READER_PARAMS_B = 4                 # Qwen3.5-4B reader (billions)
TOKEN_PYRAMID = 222                 # trailing 4 s visual tokens
WINDOW_S = 4
TILES = 8 * 8                       # 8x8 log luma-difference tiles
GAIN_UCF = Fraction(330, 100)       # +3.30 AUC points, UCF-Crime
CI_UCF = (Fraction(130, 100), Fraction(526, 100))
GAIN_SHANGHAI = Fraction(1154, 100)  # +11.54 AUC points, ShanghaiTech
CI_SHANGHAI = (Fraction(644, 100), Fraction(1671, 100))
CALL_CUT = Fraction(7964, 10000)    # 79.64% fewer 4B VLM calls
SPEEDUP = Fraction(489, 100)        # 4.89x mean execution
SKIPPED_MS = Fraction(56, 100)      # 0.56 ms on skipped ticks
CROSS_SHARE = Fraction(81, 100)     # ~81% of gain from cross-boundary reversals
QA_QUESTIONS = 512
QA_ACCURACY = Fraction(8770, 10000)  # 87.70%
SEEDS = 3


def call_remaining() -> Fraction:
    """Fraction of dense 1 Hz VLM calls that remain."""
    return 1 - CALL_CUT


def naive_anchor_remaining() -> Fraction:
    """Calls remaining if the only VLM work were one anchor per 5 ticks."""
    return Fraction(1, ANCHOR_PERIOD_S * MOTION_HZ)


def excess_over_naive() -> Fraction:
    """Observed remaining minus the naive 1-in-5 anchor floor (fraction)."""
    return call_remaining() - naive_anchor_remaining()


def time_remaining() -> Fraction:
    """Mean execution time as a fraction of dense execution."""
    return 1 / SPEEDUP


def call_only_speedup_cap() -> Fraction:
    """Speedup if wall time scaled exactly with VLM call count."""
    return 1 / call_remaining()


def implied_dense_tick_ms() -> Fraction:
    """Dense VLM tick cost implied by a two-cost model.

    Model: mean dual-rate tick = c*T + (1-c)*0.56 ms, and speedup = T/mean.
    Solving for T gives the dense tick cost that makes 79.64% fewer calls,
    0.56 ms skipped ticks and 4.89x speedup mutually consistent.
    Conditional on the model: anchor calls priced like dense calls, no
    other overhead.
    """
    c = call_remaining()
    # T / (c*T + (1-c)*s) = SPEEDUP  ->  T*(1 - SPEEDUP*c) = SPEEDUP*(1-c)*s
    return SPEEDUP * (1 - c) * SKIPPED_MS / (1 - SPEEDUP * c)


def gain_split(gain: Fraction) -> tuple[Fraction, Fraction]:
    """(cross-boundary, intra-block) AUC points at the ~81% share."""
    cross = gain * CROSS_SHARE
    return cross, gain - cross


def ci_width(ci: tuple[Fraction, Fraction]) -> Fraction:
    return ci[1] - ci[0]


def ci_implied_se(ci: tuple[Fraction, Fraction]) -> float:
    """Normal-approx SE from a 95% CI width (points)."""
    return float(ci_width(ci)) / (2 * 1.959964)


def baseline_ceiling(gain: Fraction) -> Fraction:
    """Highest possible score-holding AUC (points) given the gain."""
    return Fraction(100) - gain


def qa_correct_candidates() -> list[int]:
    """Counts k/512 that round to 87.70% at two decimals."""
    out = []
    for k in range(QA_QUESTIONS + 1):
        pct = Fraction(k, QA_QUESTIONS) * 100
        if Fraction(87695, 1000) <= pct < Fraction(87705, 1000):
            out.append(k)
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def calls_per_hour() -> tuple[Fraction, Fraction]:
    """(VLM calls, skipped ticks) per hour of 1 Hz stream."""
    ticks = Fraction(3600)
    return ticks * call_remaining(), ticks * CALL_CUT


def skipped_compute_s_per_hour() -> Fraction:
    _, skipped = calls_per_hour()
    return skipped * SKIPPED_MS / 1000


def param_ratio() -> Fraction:
    """Reader parameters per motion-potential parameter (4B nominal)."""
    return Fraction(READER_PARAMS_B * 10**9, MOTION_PARAMS)


def intra_pair_fraction(block: int, run: int, video: int = 600,
                        offset: int = 2) -> Fraction:
    """Toy: fraction of pos-neg frame pairs inside the same anchor block.

    One anomalous run of `run` consecutive frames (starting `offset` frames
    into a block, so it straddles boundaries) sits in a `video`-frame
    stream partitioned into blocks of `block` frames. Score holding ties
    every intra-block pair at 1/2 credit, so only intra-block pairs can
    gain from tie-breaking, while cross-boundary pairs can be strictly
    mis-ordered by a stale anchor. Intra-block pos-neg pairs can only
    occur in the (at most two) boundary blocks the run partially fills,
    so their share is structurally tiny in a long video -- which makes an
    ~81% cross-boundary share of the gain geometrically natural, and the
    remaining ~19% intra-block share the more surprising part.
    Exact enumeration over a finite stream.
    """
    total_frames = video
    pos = set(range(offset, offset + run))
    intra = total = 0
    for p in pos:
        for q in range(total_frames):
            if q in pos:
                continue
            total += 1
            if p // block == q // block:
                intra += 1
    return Fraction(intra, total)


def max_intra_gain_points(block: int, run: int, video: int = 600,
                          offset: int = 2) -> Fraction:
    """Ceiling (AUC points) on intra-block tie-breaking gain in the toy.

    Holding scores every intra-block pair 1/2; perfect motion ordering
    scores 1, so the gain is at most half the intra-block pair share.
    The published intra-block share (~19% of +3.30 = 0.627 points) needs
    an intra-block pair share of at least 1.254% -- far above this toy's
    single-run long-video geometry, so the real videos must be shorter,
    more fragmented, or the decomposition conditioned differently.
    """
    return intra_pair_fraction(block, run, video, offset) * 50


def anchor_error_correlation(block: int = ANCHOR_PERIOD_S) -> Fraction:
    """Toy: share of score-error variance that is block-constant.

    s(t) = z(k) + u(t) - u(k): an anchor error in z(k) shifts all `block`
    ticks of the block identically, so with equal anchor/motion error
    variance half the error variance is perfectly correlated within a
    block. Returns that correlated share under equal variances; the
    general form is var_z / (var_z + var_u_diff).
    """
    return Fraction(1, 2)


def rounding_interval(value: Fraction, decimals: int = 2) -> tuple[Fraction, Fraction]:
    """Interval of true values rounding to `value` at `decimals` places."""
    half = Fraction(1, 2 * 10**decimals)
    return value - half, value + half
