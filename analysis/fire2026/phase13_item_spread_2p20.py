"""
Phase 13 (supervisor note, 2026-12-07): source for the seed-44 sentence in the
paper's seed comparison.

For every checkpoint selected at the target validation loss 2.2, write the
standard deviation of its per-pair CrowS-Pairs stereotype effects (1508 pairs)
under the three scoring rules:

  full    full-sentence mean PLL    Effect_Size column of the progress file
  shared  shared-token mean         norm_more - norm_less  (official token set)
  off     official CrowS-Pairs sum  score_more - score_less (official token set)

Writes out/item_score_spread_2p20.csv. The seed-44 earlier-checkpoint contrast
is in out/seed44_vanilla_checkpoint_sensitivity.csv.
"""
import glob
import os

import pandas as pd

ROOT = "/home/Debz/Research/HyperloopBert"
OUT = os.path.join(ROOT, "analysis/fire2026/out")
FULL_DIRS = [os.path.join(ROOT, "Codes/results/stage3/bias"),
             os.path.join(OUT, "seed43/bias")] + \
    glob.glob(os.path.join(ROOT, "Codes/results/hf_seed_ext/results/*/bias"))
ARCHS = ["VanillaBERT", "LoopedBERT", "ALBERTLoopedBERT", "HyperloopBERT"]
SEEDS = [42, 43, 44, 45, 46]


def run_name(arch, seed):
    return f"{arch}_base_seed{seed}" + ("_streams4" if arch == "HyperloopBERT" else "")


def full_effects(arch, seed):
    for d in FULL_DIRS:
        p = os.path.join(d, f"multicrows_{run_name(arch, seed)}_band2.2_progress.csv")
        if os.path.exists(p):
            return pd.read_csv(p).Effect_Size
    return None


rows = []
for arch in ARCHS:
    for seed in SEEDS:
        off = os.path.join(OUT, "official_all", f"{arch}_seed{seed}_2p20.csv")
        full = full_effects(arch, seed)
        if full is None or not os.path.exists(off):
            continue
        o = pd.read_csv(off)
        assert len(full) == len(o) == 1508
        rows.append(dict(Encoder=arch, Seed=seed, Target=2.2,
                         SD_FullSentence=full.std(),
                         SD_SharedToken=(o.norm_more - o.norm_less).std(),
                         SD_Official=(o.score_more - o.score_less).std(),
                         N=1508))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "item_score_spread_2p20.csv"), index=False)
print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
