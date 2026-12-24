#!/usr/bin/env python3
"""Monte Carlo power simulation for D-A15 (Belebele 900 parallel items, 9B and 7B sibling pairs).

Calibrated ONLY from real KL / dNLL curves of non-verdict models
(gemma-3-4b-pt, smollm3-3b, eurollm-1.7b, llama-3.2-3b, olmo-2-1b on FLORES;
gemma-2-9b-it and mistral-7b on NTREX u16/u8). Does NOT read sibling-pair Belebele data.

Tests both:
  - margin metric: drop in log P(correct) - max_{j != correct} log P(j)
  - accuracy metric: drop in binary 0/1 accuracy
under sibling KL ratios rho=2.0 (9B, ~0.5 bits) and rho=4.0 (7B, ~1.0 bits), plus null rho=1.0.
"""
import numpy as np

N_ITEMS = 900
N_TRIALS = 2000
RNG = np.random.default_rng(20261224)

# Real non-verdict model reference (mean KL, mean dNLL per token) at each cache level.
# For 9B/7B, u6/u5/u4 are scaled from measured u8 using the median uL/u8 ratio across
# the 5 healthy non-verdict models (eurollm-1.7b, gemma-3-4b-pt, llama-3.2-3b, olmo-2-1b, smollm3-3b).
NON_VERDICT_RATIOS_KL = dict(u16=1.0, u8=1.0, u6=2.01, u5=3.58, u4=7.50)
NON_VERDICT_RATIOS_DNLL = dict(u16=1.0, u8=1.0, u6=2.33, u5=4.15, u4=9.76)

# Base (taught-language) KL and dNLL on non-verdict bases (gemma-2-9b-it for 9B, mistral-7b for 7B).
BASE_MEASURED = {
    "9b": dict(u16=(0.0036, 0.0020), u8=(0.0165, 0.0085)),
    "7b": dict(u16=(0.0042, 0.0016), u8=(0.0218, 0.0167)),
}


def level_params(pair: str, level: str) -> tuple[float, float]:
    if level in BASE_MEASURED[pair]:
        return BASE_MEASURED[pair][level]
    kl8, dn8 = BASE_MEASURED[pair]["u8"]
    return kl8 * NON_VERDICT_RATIOS_KL[level], dn8 * NON_VERDICT_RATIOS_DNLL[level]


def simulate_scenario(kl_own: float, dnll_own: float, rho: float, c_sens: float = 1.0, rq: float = 0.3, base_acc: float = 0.80, n_trials: int = N_TRIALS):
    """Simulate paired 2-model, 2-language Belebele comparison (N=900 items).

    Model for each item i and choice of sibling/language:
      - Uncompressed margin m_fp[i] ~ Normal(mu0, sd0) calibrated to base_acc.
      - Quantization perturbs logits with noise sigma = sqrt(2 * KL) and mean shift mu_drop = c_sens * dNLL.
      - Sibling language (taught to the other model) has KL_sib = rho * KL_own and dNLL_sib = rho * dNLL_own.
      - Item-level correlation rq between the two models' quantization noise on the same passage.
    Rule: confirmed iff BOTH languages' one-sided/two-sided 95% lower CI bound > 0 (z > 1.96).
    """
    # Calibrate unquantized margin distribution (mu0, sd0) for ~base_acc (e.g. 0.80 -> Phi(mu0/sd0)=0.80)
    sd0 = 2.8
    # Approximate inverse normal for 0.80: 0.8416
    mu0 = 0.8416 * sd0

    kl_sib = rho * kl_own
    dnll_sib = rho * dnll_own

    # Perturbation scale: logit-difference SD is sqrt(2) * per-logit SD, per-logit SD ~ sqrt(2*KL)
    # Wait: for two logits, noise on margin is sqrt(2 * 2 * KL) = 2 * sqrt(KL) in the worst case;
    # we use sqrt(2 * KL) as the standard single-step KL -> logit SD approximation (conservative/optimistic checked below).
    sig_own = np.sqrt(2.0 * kl_own)
    sig_sib = np.sqrt(2.0 * kl_sib)
    mu_own = c_sens * dnll_own
    mu_sib = c_sens * dnll_sib

    # Paired item-level margin difference D = drop_sib - drop_own (for one language; two independent taught languages).
    # Mean difference E[D] = mu_sib - mu_own; Var(D) = sig_own^2 + sig_sib^2 - 2*rq*sig_own*sig_sib.
    var_d = sig_own ** 2 + sig_sib ** 2 - 2.0 * rq * sig_own * sig_sib
    se_d = np.sqrt(max(var_d, 1e-12) / N_ITEMS)
    ed = mu_sib - mu_own

    # Analytical + Monte Carlo check for margin metric (normal approx of mean over 900 items is near-exact):
    m_draws_a = RNG.normal(ed, se_d, size=n_trials)
    m_draws_b = RNG.normal(ed, se_d, size=n_trials)
    power_margin = float(np.mean((m_draws_a > 1.96 * se_d) & (m_draws_b > 1.96 * se_d)))

    # Binary accuracy simulation (vectorized per trial in chunks to stay tiny in RAM)
    acc_hits = 0
    acc_own_sum = 0.0
    acc_sib_sum = 0.0
    # Shared across models via rq on the quantization noise too:
    chunk = 250
    for start in range(0, n_trials, chunk):
        b = min(chunk, n_trials - start)
        m_fp = RNG.normal(mu0, sd0, size=(b, N_ITEMS))
        z_shared = RNG.standard_normal((b, N_ITEMS))
        z_own = np.sqrt(rq) * z_shared + np.sqrt(1.0 - rq) * RNG.standard_normal((b, N_ITEMS))
        z_sib = np.sqrt(rq) * z_shared + np.sqrt(1.0 - rq) * RNG.standard_normal((b, N_ITEMS))
        ok_own_a = (m_fp - mu_own + sig_own * z_own) > 0
        ok_sib_a = (m_fp - mu_sib + sig_sib * z_sib) > 0
        diff_a = ok_own_a.astype(float) - ok_sib_a.astype(float)  # drop_sib - drop_own
        mean_a = diff_a.mean(axis=1)
        se_a = np.maximum(diff_a.std(axis=1, ddof=1) / np.sqrt(N_ITEMS), 1e-9)

        # Second taught language (independent passage set or paired)
        m_fp2 = RNG.normal(mu0, sd0, size=(b, N_ITEMS))
        z_sh2 = RNG.standard_normal((b, N_ITEMS))
        z_o2 = np.sqrt(rq) * z_sh2 + np.sqrt(1.0 - rq) * RNG.standard_normal((b, N_ITEMS))
        z_s2 = np.sqrt(rq) * z_sh2 + np.sqrt(1.0 - rq) * RNG.standard_normal((b, N_ITEMS))
        ok_own_b = (m_fp2 - mu_own + sig_own * z_o2) > 0
        ok_sib_b = (m_fp2 - mu_sib + sig_sib * z_s2) > 0
        diff_b = ok_own_b.astype(float) - ok_sib_b.astype(float)
        mean_b = diff_b.mean(axis=1)
        se_b = np.maximum(diff_b.std(axis=1, ddof=1) / np.sqrt(N_ITEMS), 1e-9)

        acc_hits += int(np.sum((mean_a > 1.96 * se_a) & (mean_b > 1.96 * se_b)))
        acc_own_sum += float(ok_own_a.mean(axis=1).sum())
        acc_sib_sum += float(ok_sib_a.mean(axis=1).sum())

    return dict(
        kl_own=kl_own,
        dnll_own=dnll_own,
        expected_margin_gap=ed,
        se_margin=se_d,
        power_margin=power_margin,
        power_acc=acc_hits / n_trials,
        acc_own=acc_own_sum / n_trials,
        acc_sib=acc_sib_sum / n_trials,
    )


def main():
    print(f"Monte Carlo power simulation (N={N_ITEMS}, trials={N_TRIALS}, alpha=0.05 two-sided both langs, rq=0.3)")
    print("Pair | Level | KL_own | dNLL_own | E[dM] (c=1) | SE(dM) | Pwr_M(c=0.5) | Pwr_M(c=1.0) | Pwr_M(c=2.0) | Pwr_Acc(c=1) | Acc_own/sib")
    print("-" * 124)
    for pair, rho in (("9b", 2.0), ("7b", 4.0)):
        for level in ("u16", "u8", "u6", "u5", "u4"):
            kl_o, dn_o = level_params(pair, level)
            r05 = simulate_scenario(kl_o, dn_o, rho, c_sens=0.5, n_trials=N_TRIALS)
            r10 = simulate_scenario(kl_o, dn_o, rho, c_sens=1.0, n_trials=N_TRIALS)
            r20 = simulate_scenario(kl_o, dn_o, rho, c_sens=2.0, n_trials=N_TRIALS)
            print(
                f"{pair:4s} | {level:5s} | {kl_o:6.4f} | {dn_o:8.4f} | {r10['expected_margin_gap']:+11.4f} | {r10['se_margin']:6.4f} | "
                f"{r05['power_margin']:12.3f} | {r10['power_margin']:12.3f} | {r20['power_margin']:12.3f} | {r10['power_acc']:12.3f} | "
                f"{r10['acc_own']*100:5.1f}%/{r10['acc_sib']*100:5.1f}%"
            )

    print("\nNull Type-I error check (rho=1.0, c=1.0):")
    for pair in ("9b", "7b"):
        kl_o, dn_o = level_params(pair, "u4")
        rn = simulate_scenario(kl_o, dn_o, rho=1.0, c_sens=1.0, n_trials=N_TRIALS)
        print(f"  {pair} u4 null: P(both lo>0) margin={rn['power_margin']:.4f}, acc={rn['power_acc']:.4f}")

    # Also test sensitivity to rq (0.0 vs 0.5) and higher sigma=sqrt(4*KL) at c=1.0 on u8/u6/u4
    print("\nSensitivity to item noise correlation rq (c=1.0, margin power):")
    for pair, rho in (("9b", 2.0), ("7b", 4.0)):
        for level in ("u16", "u8", "u6", "u4"):
            kl_o, dn_o = level_params(pair, level)
            p0 = simulate_scenario(kl_o, dn_o, rho, c_sens=1.0, rq=0.0, n_trials=N_TRIALS)["power_margin"]
            p3 = simulate_scenario(kl_o, dn_o, rho, c_sens=1.0, rq=0.3, n_trials=N_TRIALS)["power_margin"]
            p5 = simulate_scenario(kl_o, dn_o, rho, c_sens=1.0, rq=0.5, n_trials=N_TRIALS)["power_margin"]
            print(f"  {pair} {level:3s}: rq=0.0 -> {p0:.3f} | rq=0.3 -> {p3:.3f} | rq=0.5 -> {p5:.3f}")

    print("\nConservative check (sigma = 2 * sqrt(KL), 2-logit margin diff, N=900, rq=0.3, c=1.0):")
    rng_c = np.random.default_rng(7)
    for pair, rho in (("9b", 2.0), ("7b", 4.0)):
        for level in ("u16", "u8", "u6", "u5", "u4"):
            kl_o, dn_o = level_params(pair, level)
            sig_o, sig_s = 2.0 * np.sqrt(kl_o), 2.0 * np.sqrt(rho * kl_o)
            se = np.sqrt((sig_o ** 2 + sig_s ** 2 - 2.0 * 0.3 * sig_o * sig_s) / N_ITEMS)
            ed = (rho - 1.0) * dn_o
            a = rng_c.normal(ed, se, 5000)
            b = rng_c.normal(ed, se, 5000)
            pwr = float(np.mean((a > 1.96 * se) & (b > 1.96 * se)))
            print(f"  {pair} {level:3s}: E[dM]={ed:+.4f}, SE={se:.4f}, Pwr_M(sigma=2*sqrt(KL))={pwr:.3f}")


if __name__ == "__main__":
    main()
