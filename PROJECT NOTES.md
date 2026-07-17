# Entry, Competition, and Licensing Policy in Indian Pharmacy Markets
### A structural IO + game theory project

## 1. The question
How does government licensing stringency (e.g. Pharmacy Council of India
norms vs. a Jan Aushadhi-style simplified licensing regime) affect the
number of pharmacies that enter local Indian towns, and what stringency
level would a welfare-maximizing regulator choose?

## 2. Why this framework
This follows the "ingredients of a structural model" from Schrimpf's
course (Question → Context → Economic model → Data → Econometric
specification → Estimation), applied to Bresnahan & Reiss's (1991) entry
model — chosen because **it only needs data on the number of firms per
market and market size**, which is realistic to obtain (or simulate) for
an undergraduate project. No price or profit data required.

## 3. The two layers of game theory
1. **Firms vs. firms (Cournot):** in each town, pharmacies compete as
   Cournot quantity-setters. Profit per firm falls as more firms enter
   (`(a-c)²/(b(n+1)²)`), so entry stops once the next firm's expected
   profit turns negative — a classic **free-entry Nash equilibrium**.
2. **Government vs. firms (Stackelberg):** the government moves first,
   setting licensing stringency `τ` (which shifts firms' fixed costs
   `F0`). Firms then play the Cournot-entry game in response. The
   government picks `τ` to maximize its own objective **anticipating**
   how firms will respond — a two-stage (Stackelberg) game.

## 4. Model equations
- Demand: `p = a − b·Q`
- Cournot variable profit per firm: `v(n) = (a−c)² / (b(n+1)²)`
- Town profit: `Π(n) = S·v(n) − [F0 + δ(n−1) + γ·x + ε]`
- Equilibrium `n*`: largest `n` with `Π(n) ≥ 0`
- Entry threshold: `S(n) = [F0 + δ(n−1) + γ·x̄] / v(n)` — the minimum
  town size needed to support `n` firms (directly comparable to
  Bresnahan & Reiss's Table 5 "entry threshold ratios")

## 5. Estimation
Maximum likelihood on simulated `(S_m, x_m, n_m)` alone, using the
ordered-probit-style likelihood from the slides:
`P(n | S, x; θ) = Φ(net_profit(n)) − Φ(net_profit(n+1))`
Sigma is normalized to 1 (a standard probit scale normalization — only
`θ/σ` is identified from entry counts). The script recovers `F0`, the
fixed-cost congestion parameter, and the remoteness effect, closely
matching the true simulated values — this is the "proof" that policy
parameters are identifiable from entry data alone, before you'd even
need to collect real price/profit data.

## 6. Policy result
Comparing a strict-licensing regime to a reform regime shows:
- Reform lowers entry thresholds at every `n` → more pharmacies per town
  on average, especially in smaller/remote towns.
- Modeling the government's trade-off between **access** (pharmacies per
  capita) and a **quality/counterfeit-drug risk** that rises sharply
  under very loose oversight produces an **interior optimal stringency**
  (τ* ≈ 0.2 in this calibration) — i.e. some liberalization from the
  status quo, but not full deregulation. This is the kind of result a
  government think tank (e.g. NITI Aayog) might report.

## 7. How to extend this for a real project
- Replace simulated data with real data: Economic Census / ASI
  establishment counts by district, Census town population, and PCI
  registration data by state.
- Add real Indian institutional detail: state-level variation in
  Pharmacy Act enforcement, Jan Aushadhi Kendra counts (published by
  the Pharmaceuticals & Medical Devices Bureau of India), GST input-tax
  credit rules for pharmacies.
- Extend the Cournot stage to a richer conduct model (e.g. estimate
  conduct parameter as in "new empirical industrial organization") if
  price data becomes available.
- Sensitivity analysis: re-run the government's optimization under
  different `w1/w2/w3` weights to show how the "right" policy depends
  on how much society weights access vs. drug-safety risk — good
  material for a game theory discussion of regulator preferences.

## Files
- `simulation.py` — full model, estimation, and plotting code
- `results.png` — 4-panel figure (entry outcomes, thresholds, optimal
  policy, access/risk trade-off)
- `data_strict.csv`, `data_reform.csv` — simulated town-level datasets
- `summary.txt` — numeric results printed by the script
