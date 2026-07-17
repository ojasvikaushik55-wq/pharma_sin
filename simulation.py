"""
Entry & Competition in Indian Pharmacy Markets
------------------------------------------------
A structural IO model (Bresnahan & Reiss, 1991 style) of pharmacy entry
across isolated Indian towns, extended with a government "leader" that
sets licensing stringency, and firms ("followers") that play a
Cournot-entry game in response. This is a Stackelberg game between the
regulator and the industry.

Sections:
  1. Primitives & data generating process (synthetic Indian towns)
  2. Equilibrium entry rule (economic model)
  3. Two policy regimes: strict PCI-style licensing vs a reform
     (Jan Aushadhi-style simplified licensing)
  4. Structural estimation (MLE) on simulated data -> recovers true
     parameters, proving the model is identified from entry counts alone
  5. Government's optimal policy problem (Stackelberg leader) - grid
     search over stringency to maximize a welfare/access objective
"""

import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# ----------------------------------------------------------------------
# 1. PRIMITIVES
# ----------------------------------------------------------------------
# Demand (per-capita, linear): p = a - b*q_total_per_capita
# Variable profit per firm when n firms compete a la Cournot:
#     v(n) = (a - c)^2 / (b * (n+1)^2)
# Town-level variable profit = S_m * v(n)      (S_m = town population, in '000s)
#
# Fixed cost of operating a pharmacy in town m when n-th firm enters:
#     F_m(n) = F0 + delta*(n-1) + gamma*x_m + eps_m
#   F0     = base compliance/setup cost set by licensing regime (POLICY LEVER)
#   delta  = congestion in fixed costs (rent rises as more pharmacies open)
#   gamma  = effect of town characteristic x_m (e.g. remoteness) on fixed cost
#   eps_m  = town-specific unobserved cost shock ~ N(0, sigma^2)

a, b, c = 17.0, 1.0, 12.0        # demand intercept, slope, marginal cost
delta = 0.35                      # fixed cost congestion parameter
gamma = 0.08                      # remoteness effect on fixed cost
sigma = 1.0                       # std dev of unobserved cost shock
                                   # (normalized to 1, as in the slide's
                                   #  Estimation section: only the SCALE of
                                   #  theta relative to sigma is identified
                                   #  from entry counts alone, exactly as in
                                   #  a standard probit model, so sigma is
                                   #  fixed rather than freely estimated)
N_MAX = 8                         # max firms considered per market

def variable_profit_per_s(n, a=a, b=b, c=c):
    """Cournot variable profit per unit of market size, n active firms."""
    return (a - c) ** 2 / (b * (n + 1) ** 2)

def fixed_cost(n, F0, x_m, eps_m, delta=delta, gamma=gamma):
    return F0 + delta * (n - 1) + gamma * x_m + eps_m

def equilibrium_n(S_m, x_m, eps_m, F0, n_max=N_MAX):
    """Find equilibrium number of active pharmacies in a market:
       largest n such that profit(n) >= 0 (profit(n+1) < 0 is implied
       for a profit function decreasing in n, which holds here)."""
    n_star = 0
    for n in range(1, n_max + 1):
        profit_n = S_m * variable_profit_per_s(n) - fixed_cost(n, F0, x_m, eps_m)
        if profit_n >= 0:
            n_star = n
        else:
            break
    return n_star

# ----------------------------------------------------------------------
# 2. SYNTHETIC INDIAN TOWNS  (mirrors Bresnahan-Reiss's 202 isolated markets)
# ----------------------------------------------------------------------
M = 250  # number of isolated towns
# Population: lognormal, 5,000 - 150,000 residents (in '000s of relevant pop -> use /1000 scale)
population = rng.lognormal(mean=np.log(25), sigma=0.55, size=M)
population = np.clip(population, 5, 150)          # thousands of residents
S = population / 10.0                               # rescaled market-size index

# Town characteristic x_m: "remoteness" index (0 = near a city, 1 = very remote)
# -> raises fixed cost (harder logistics, less staff availability)
remoteness = rng.beta(2, 3, size=M)

df_base = pd.DataFrame({"town": np.arange(M), "population_000s": population,
                         "S": S, "remoteness": remoteness})

# ----------------------------------------------------------------------
# 3. TWO LICENSING REGIMES
# ----------------------------------------------------------------------
# Regime A - STRICT: current Pharmacy Council of India-style norms
#   (minimum floor area, mandatory registered pharmacist on-site at all
#   hours, strict distance/clustering rules) -> high fixed compliance cost
# Regime B - REFORM: Jan Aushadhi-style simplified licensing for generic
#   drug outlets (lower compliance burden, subsidised setup) -> lower F0
F0_strict = 6.0
F0_reform = 3.5    # reform cuts base fixed cost by ~40%

def simulate_regime(F0, label):
    eps = rng.normal(0, sigma, size=M)
    n_eq = [equilibrium_n(S[i], remoteness[i], eps[i], F0) for i in range(M)]
    out = df_base.copy()
    out["n_firms"] = n_eq
    out["eps"] = eps
    out["regime"] = label
    return out

data_strict = simulate_regime(F0_strict, "Strict licensing (status quo)")
data_reform = simulate_regime(F0_reform, "Reformed licensing (Jan Aushadhi-style)")

# ----------------------------------------------------------------------
# 4. STRUCTURAL ESTIMATION (MLE) - can we recover F0 from entry counts alone?
# ----------------------------------------------------------------------
# Likelihood follows the slide's Estimation section:
#  P(n | S_m, x_m; theta) = Phi(cutoff(n)) - Phi(cutoff(n+1))
# where cutoff(n) = [S_m*v(n) - delta*(n-1) - gamma*x_m - F0] / sigma
# We estimate theta = (F0, delta, gamma, sigma) by MLE using only
# (S_m, x_m, n_m) -- exactly the limited data BR91 used (no prices/profits).

def neg_log_likelihood(theta, S_vec, x_vec, n_vec, n_max=N_MAX):
    # sigma is normalized to 1 (scale normalization, as in a standard
    # probit model) -- only theta relative to sigma is identified from
    # entry counts alone, so we do not estimate sigma freely.
    F0_, delta_, gamma_ = theta
    ll = 0.0
    for S_m, x_m, n_m in zip(S_vec, x_vec, n_vec):
        def net_profit(n):
            return S_m * variable_profit_per_s(n) - (F0_ + delta_ * (n - 1) + gamma_ * x_m)
        upper = stats.norm.cdf(net_profit(n_m))
        if n_m < n_max:
            lower = stats.norm.cdf(net_profit(n_m + 1))
        else:
            lower = 0.0
        prob = max(upper - lower, 1e-10)
        ll += np.log(prob)
    return -ll

def estimate(data):
    theta0 = np.array([4.0, 0.2, 0.1])  # starting guess
    res = optimize.minimize(
        neg_log_likelihood, theta0,
        args=(data["S"].values, data["remoteness"].values, data["n_firms"].values),
        method="Nelder-Mead",
        options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4},
    )
    F0_hat, delta_hat, gamma_hat = res.x
    return {"F0_hat": F0_hat, "delta_hat": delta_hat,
            "gamma_hat": gamma_hat, "sigma_hat": 1.0,
            "converged": res.success, "nll": res.fun}

est_strict = estimate(data_strict)
est_reform = estimate(data_reform)

print("=== Structural estimation: recovering true parameters from entry counts ===")
print(f"TRUE params (strict regime): F0={F0_strict}, delta={delta}, gamma={gamma}, sigma={sigma}")
print("ESTIMATED (strict):", est_strict)
print()
print(f"TRUE params (reform regime): F0={F0_reform}, delta={delta}, gamma={gamma}, sigma={sigma}")
print("ESTIMATED (reform):", est_reform)

# ----------------------------------------------------------------------
# 5. ENTRY-THRESHOLD RATIOS  (replicate BR91 Table 5 style output)
# ----------------------------------------------------------------------
def entry_thresholds(data, n_levels=5):
    """For each n = 1..n_levels, find the minimum S at which n firms are supported
       (average over towns with remoteness near sample mean, ignoring shocks)."""
    x_bar = data["remoteness"].mean()
    thresholds = []
    F0_hat = estimate(data)["F0_hat"]
    for n in range(1, n_levels + 1):
        # S* solves S*v(n) - (F0 + delta*(n-1) + gamma*x_bar) = 0
        S_star = (F0_hat + delta * (n - 1) + gamma * x_bar) / variable_profit_per_s(n)
        thresholds.append(S_star)
    return thresholds

th_strict = entry_thresholds(data_strict)
th_reform = entry_thresholds(data_reform)

# ----------------------------------------------------------------------
# 6. GOVERNMENT'S PROBLEM: Stackelberg leader chooses licensing stringency
# ----------------------------------------------------------------------
# Government objective (illustrative): balance ACCESS (pharmacies per
# capita -> lowers drug price/travel cost for patients) against
# OVERSUPPLY / quality-dilution cost (too many small outlets -> harder
# to monitor drug quality, more spurious/unregulated sellers).
#
#   W(tau) = w1 * avg_access(tau) - w2 * avg_oversupply_cost(tau)
#
# where tau in [0,1] is stringency (0 = fully liberalised, 1 = current
# strict norms), and F0(tau) = F0_reform + tau*(F0_strict - F0_reform)

w1, w2, w3 = 10.0, 1.4, 1.6

def government_welfare(tau, n_firms_cap=6):
    F0_tau = F0_reform + tau * (F0_strict - F0_reform)
    eps = rng.normal(0, sigma, size=M)  # fresh shocks each policy eval (average over draws below)
    n_eq = np.array([equilibrium_n(S[i], remoteness[i], eps[i], F0_tau) for i in range(M)])
    access = (n_eq / population).mean()          # pharmacies per '000 population
    congestion_cost = np.mean(np.maximum(n_eq - n_firms_cap, 0) ** 2)
    # Counterfeit/quality-risk cost: very loose licensing (tau near 0) means
    # weaker oversight of who can sell medicines -> rises sharply as tau -> 0.
    # This captures a real concern voiced about India's pharmacy sector:
    # easier entry raises access but also spurious/unlicensed drug-seller risk.
    quality_risk_cost = 0.02 / (tau + 0.12)
    return w1 * access - w2 * congestion_cost - w3 * quality_risk_cost, access, congestion_cost + quality_risk_cost

taus = np.linspace(0, 1, 25)
welfare_curve, access_curve, oversupply_curve = [], [], []
for tau in taus:
    # average over several shock draws to smooth the curve
    reps = [government_welfare(tau) for _ in range(15)]
    welfare_curve.append(np.mean([r[0] for r in reps]))
    access_curve.append(np.mean([r[1] for r in reps]))
    oversupply_curve.append(np.mean([r[2] for r in reps]))

tau_star = taus[int(np.argmax(welfare_curve))]
print(f"\nGovernment's optimal stringency tau* = {tau_star:.2f}  "
      f"(0 = full liberalisation, 1 = current strict PCI-style norms)")

# ----------------------------------------------------------------------
# PLOTS
# ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# (a) Distribution of number of firms: strict vs reform
ax = axes[0, 0]
bins = np.arange(0, N_MAX + 2) - 0.5
ax.hist(data_strict["n_firms"], bins=bins, alpha=0.6, label="Strict licensing", color="#c0392b")
ax.hist(data_reform["n_firms"], bins=bins, alpha=0.6, label="Reformed licensing", color="#2980b9")
ax.set_xlabel("Number of pharmacies in town")
ax.set_ylabel("Number of towns")
ax.set_title("(a) Entry outcomes: strict vs reformed licensing")
ax.legend()

# (b) Entry thresholds S(n) - BR91 Table 5 style
ax = axes[0, 1]
ns = np.arange(1, 6)
ax.plot(ns, th_strict, "o-", color="#c0392b", label="Strict licensing")
ax.plot(ns, th_reform, "s-", color="#2980b9", label="Reformed licensing")
ax.set_xlabel("n (number of firms)")
ax.set_ylabel("Entry threshold S(n)  [market-size index]")
ax.set_title("(b) Estimated entry thresholds (recovered via MLE)")
ax.legend()

# (c) Government welfare vs stringency (Stackelberg leader's problem)
ax = axes[1, 0]
ax.plot(taus, welfare_curve, color="#27ae60", linewidth=2)
ax.axvline(tau_star, linestyle="--", color="gray")
ax.set_xlabel("Licensing stringency tau  (0=liberal, 1=strict)")
ax.set_ylabel("Government welfare objective")
ax.set_title(f"(c) Government's optimal policy: tau* = {tau_star:.2f}")

# (d) Access vs oversupply tradeoff
ax = axes[1, 1]
ax.plot(taus, access_curve, color="#2980b9", label="Access (pharmacies / '000 pop)")
ax2 = ax.twinx()
ax2.plot(taus, oversupply_curve, color="#c0392b", label="Oversupply/quality-risk cost")
ax.set_xlabel("Licensing stringency tau")
ax.set_ylabel("Access", color="#2980b9")
ax2.set_ylabel("Oversupply cost", color="#c0392b")
ax.set_title("(d) The regulator's trade-off")

plt.tight_layout()
plt.savefig("/home/claude/pharma_sim/results.png", dpi=150)
print("\nSaved plots to results.png")

# Save data + estimation summary
data_strict.to_csv("/home/claude/pharma_sim/data_strict.csv", index=False)
data_reform.to_csv("/home/claude/pharma_sim/data_reform.csv", index=False)

summary = f"""STRUCTURAL ESTIMATION SUMMARY
================================
True parameters used to simulate data:
  Strict regime: F0={F0_strict}, delta={delta}, gamma={gamma}, sigma={sigma}
  Reform regime: F0={F0_reform}, delta={delta}, gamma={gamma}, sigma={sigma}

MLE estimates recovered from simulated entry counts only (n_m, S_m, x_m):
  Strict regime estimate: {est_strict}
  Reform regime estimate: {est_reform}

Entry thresholds S(n), n=1..5:
  Strict:  {[round(t,2) for t in th_strict]}
  Reform:  {[round(t,2) for t in th_reform]}

Government's optimal licensing stringency (Stackelberg leader problem):
  tau* = {tau_star:.3f}  (0 = fully liberalised Jan-Aushadhi-style, 1 = current strict PCI norms)
"""
with open("/home/claude/pharma_sim/summary.txt", "w") as f:
    f.write(summary)
print(summary)
