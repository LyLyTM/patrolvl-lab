"""Print the seven audit tables for patrolvl-lab (exact fractions)."""
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import patrolvl_lab as p


def pct(fr: Fraction, digits: int = 2) -> str:
    return f"{float(fr) * 100:.{digits}f}%"


print("== 1. Census ==")
print(f"anchor every {p.ANCHOR_PERIOD_S}s (0.2 Hz), motion {p.MOTION_HZ} Hz, "
      f"{p.MOTION_PARAMS:,} motion params vs ~{p.READER_PARAMS_B}B reader "
      f"(ratio {float(p.param_ratio()):,.0f}x), {p.TOKEN_PYRAMID} tokens / "
      f"{p.WINDOW_S}s window, {p.TILES} tiles, {p.SEEDS} seeds")

print("\n== 2. Call budget vs naive anchor floor ==")
print(f"calls remaining {p.call_remaining()} = {pct(p.call_remaining())}; "
      f"naive 1-in-5 anchor {pct(p.naive_anchor_remaining())}; "
      f"excess {p.excess_over_naive()} = {float(p.excess_over_naive())*100:.2f} points "
      f"({float(p.excess_over_naive()/p.naive_anchor_remaining())*100:.1f}% over floor)")
calls, skipped = p.calls_per_hour()
print(f"per hour: {float(calls):.2f} VLM calls, {float(skipped):.2f} skipped ticks, "
      f"skipped compute {float(p.skipped_compute_s_per_hour()):.3f} s")

print("\n== 3. Speedup consistency (two-cost model) ==")
print(f"time remaining {p.time_remaining()} = {pct(p.time_remaining())}; "
      f"call-only speedup cap {float(p.call_only_speedup_cap()):.4f}x vs observed "
      f"{float(p.SPEEDUP)}x ({float(p.SPEEDUP/p.call_only_speedup_cap())*100:.2f}% of cap)")
print(f"implied dense tick cost {float(p.implied_dense_tick_ms()):.1f} ms "
      f"(conditional: anchor priced like dense, no other overhead)")

print("\n== 4. AUC gains and CIs ==")
for name, gain, ci in [("UCF-Crime", p.GAIN_UCF, p.CI_UCF),
                       ("ShanghaiTech", p.GAIN_SHANGHAI, p.CI_SHANGHAI)]:
    se = p.ci_implied_se(ci)
    print(f"{name}: +{float(gain):.2f} points CI [{float(ci[0]):.2f}, {float(ci[1]):.2f}] "
          f"width {float(p.ci_width(ci)):.2f}, implied SE {se:.2f}, z={float(gain)/se:.2f}, "
          f"baseline ceiling {float(p.baseline_ceiling(gain)):.2f}")
print(f"gain ratio Shanghai/UCF = {p.GAIN_SHANGHAI/p.GAIN_UCF} = "
      f"{float(p.GAIN_SHANGHAI/p.GAIN_UCF):.3f}; CIs disjoint, gap "
      f"{float(p.CI_SHANGHAI[0]-p.CI_UCF[1]):.2f} points")

print("\n== 5. Where the gain comes from (~81% cross-boundary) ==")
for name, gain in [("UCF-Crime", p.GAIN_UCF), ("ShanghaiTech", p.GAIN_SHANGHAI)]:
    cross, intra = p.gain_split(gain)
    print(f"{name}: cross-boundary {float(cross):.4f} points, "
          f"intra-block tie-breaking {float(intra):.4f} points")

print("\n== 6. Reader QA: 87.70% on 512 ==")
print(f"counts rounding to 87.70%: {p.qa_correct_candidates()} "
      f"({p.qa_correct_candidates()[0]}/512 = {449/512*100:.4f}%, 63 wrong)")
lo, hi = p.wilson(449, 512)
print(f"Wilson 95% CI [{lo*100:.2f}%, {hi*100:.2f}%]")

print("\n== 7. Toy: intra-block pair share vs anomaly run length ==")
for run in (5, 15, 30, 60, 300):
    fr = p.intra_pair_fraction(5, run)
    print(f"run {run:>3}s in 600s video: intra-block pos-neg pairs "
          f"{float(fr)*100:.4f}% of all pairs")
