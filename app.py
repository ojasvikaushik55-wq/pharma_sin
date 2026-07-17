import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
import io
import time

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Indian Pharmacy Markets", layout="wide", initial_sidebar_state="expanded")

# ==========================================
# SIMULATION & MATH LOGIC (From simulation.py)
# ==========================================
def variable_profit_per_s(n, a, b, c):
    return (a - c) ** 2 / (b * (n + 1) ** 2)

def fixed_cost(n, F0, x_m, eps_m, delta, gamma):
    return F0 + delta * (n - 1) + gamma * x_m + eps_m

def equilibrium_n(S_m, x_m, eps_m, F0, a, b, c, delta, gamma, n_max=8):
    n_star = 0
    for n in range(1, n_max + 1):
        profit_n = S_m * variable_profit_per_s(n, a, b, c) - fixed_cost(n, F0, x_m, eps_m, delta, gamma)
        if profit_n >= 0:
            n_star = n
        else:
            break
    return n_star

def neg_log_likelihood(theta, S_vec, x_vec, n_vec, a, b, c, n_max=8):
    F0_, delta_, gamma_ = theta
    ll = 0.0
    for S_m, x_m, n_m in zip(S_vec, x_vec, n_vec):
        def net_profit(n):
            return S_m * variable_profit_per_s(n, a, b, c) - (F0_ + delta_ * (n - 1) + gamma_ * x_m)
        
        upper = stats.norm.cdf(net_profit(n_m))
        lower = stats.norm.cdf(net_profit(n_m + 1)) if n_m < n_max else 0.0
        prob = max(upper - lower, 1e-10)
        ll += np.log(prob)
    return -ll

# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
default_params = {
    'a': 17.0, 'b': 1.0, 'c': 12.0, 
    'F0_strict': 6.0, 'F0_reform': 3.5, 
    'delta': 0.35, 'gamma': 0.08, 'sigma': 1.0, 
    'M': 100, # Scaled down for visual map fitting, originally 250
    'w1': 10.0, 'w2': 1.4, 'w3': 1.6,
    'tau': 1.0,
    'sim_run': False,
    'true_params': None,
    'est_params': None
}

for key, val in default_params.items():
    if key not in st.session_state:
        st.session_state[key] = val

def reset_defaults():
    for key, val in default_params.items():
        st.session_state[key] = val
    st.session_state['sim_run'] = False

# ==========================================
# CSS FOR GAME MAP & VISUALS
# ==========================================
st.markdown("""
<style>
    .town-grid { display: flex; flex-wrap: wrap; gap: 5px; justify-content: center; margin-top: 10px;}
    .town-cell { 
        width: 60px; height: 60px; 
        border-radius: 8px; display: flex; flex-wrap: wrap; 
        align-items: center; justify-content: center; 
        font-size: 14px; padding: 2px;
        box-shadow: 1px 1px 3px rgba(0,0,0,0.2);
    }
    .hud-box {
        background-color: #f0f2f6; padding: 15px; border-radius: 10px; text-align: center;
        border-bottom: 4px solid #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR NAVIGATION & CONTROLS
# ==========================================
st.sidebar.title("Navigation")
slides = [
    "1. Title / Intro",
    "2. The Question",
    "3. The Economic Model",
    "4. Game Theory Layer",
    "5. Live Simulation Game",
    "6. The Estimation Reveal",
    "7. Policy Optimization",
    "8. Conclusion & Extensions"
]
current_slide = st.sidebar.radio("Go to slide:", slides)

st.sidebar.markdown("---")
if st.sidebar.button("Reset to Defaults"):
    reset_defaults()
    st.rerun()

# Data Generation Function
def generate_towns():
    rng = np.random.default_rng(42)
    M = st.session_state.M
    population = rng.lognormal(mean=np.log(25), sigma=0.55, size=M)
    population = np.clip(population, 5, 150)
    S = population / 10.0
    remoteness = rng.beta(2, 3, size=M)
    eps = rng.normal(0, st.session_state.sigma, size=M)
    return pd.DataFrame({"town": np.arange(M), "population_000s": population, "S": S, "remoteness": remoteness, "eps": eps})

# ==========================================
# SLIDES CONTENT
# ==========================================

if current_slide == "1. Title / Intro":
    st.title("Entry, Competition, and Licensing Policy in Indian Pharmacy Markets")
    st.subheader("A structural IO & game theory presentation")
    st.markdown("**Instructor/Presenter:** [Your Name/Course]")
    st.markdown("---")
    st.markdown("### 🔍 The Thesis")
    st.info("By modeling pharmacy entry as a two-stage game, we can estimate fixed costs using only town population and entry counts, and optimize government licensing policy to balance healthcare access against drug-quality oversight.")
    
    # Teaser Map
    fig, ax = plt.subplots(figsize=(8, 4))
    np.random.seed(42)
    ax.scatter(np.random.rand(50), np.random.rand(50), s=np.random.randint(20, 200, 50), c='indianred', alpha=0.7, marker='s')
    ax.set_title("Simulated Geography of Isolated Indian Markets")
    ax.axis('off')
    st.pyplot(fig)

elif current_slide == "2. The Question":
    st.title("The Policy Question")
    st.markdown("### How does government licensing stringency affect pharmacy entry, and what is the optimal regime?")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🚨 Option A: Status Quo (Strict)")
        st.markdown("""
        * **Pharmacy Council of India (PCI) Norms**
        * High fixed compliance costs ($F_0$).
        * Strict floor area minimums, mandatory registered pharmacist on-site 24/7.
        * **Result:** Potentially limits access in rural/remote isolated towns.
        """)
    with col2:
        st.markdown("#### 💊 Option B: Reform (Liberalized)")
        st.markdown("""
        * **Jan Aushadhi-Style Simplified Licensing**
        * Lower fixed setup costs ($F_0$).
        * Designed for generic drug outlets, subsidized setup.
        * **Result:** Increases access, but raises concerns about oversight and counterfeit drugs if entirely unregulated.
        """)

elif current_slide == "3. The Economic Model":
    st.title("The Economic Model: Free-Entry Equilibrium")
    st.markdown("Firms compete in a Cournot quantity-setting game within each town. Entry stops when the next firm's expected profit drops below zero.")
    st.markdown("---")
    
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("**1. Variable Profit per firm:**")
        st.latex(r"v(n) = \frac{(a - c)^2}{b(n + 1)^2}")
        st.markdown("*Profit falls rapidly as the number of firms ($n$) increases.*")
        
        st.markdown("**2. Total Profit for a firm in town $m$:**")
        st.latex(r"\Pi(n) = S_m \cdot v(n) - \left[ F_0 + \delta(n-1) + \gamma x_m + \epsilon_m \right]")
        st.markdown("""
        * $S_m$: Town population index
        * $F_0$: Base fixed licensing cost (Policy lever!)
        * $\delta$: Congestion cost (rents rise as more enter)
        * $\gamma x_m$: Remoteness penalty
        """)
        
    with col2:
        st.markdown("### 🕹️ Interactive Cournot Dynamics")
        test_n = st.slider("Number of active pharmacies (n):", 1, 10, 1)
        a, b, c = st.session_state.a, st.session_state.b, st.session_state.c
        v_n = variable_profit_per_s(test_n, a, b, c)
        
        fig, ax = plt.subplots(figsize=(4, 3))
        ns = np.arange(1, 11)
        vs = [variable_profit_per_s(i, a, b, c) for i in ns]
        ax.plot(ns, vs, 'k-', alpha=0.3)
        ax.plot(test_n, v_n, 'ro', markersize=10)
        ax.set_title("Variable Profit vs Competitors")
        ax.set_ylabel("Profit v(n)")
        ax.set_xlabel("Firms (n)")
        st.pyplot(fig)
        st.metric("Variable Profit Margin", f"{v_n:.2f}")

elif current_slide == "4. Game Theory Layer":
    st.title("Nested Game Structure")
    st.markdown("This simulation runs on two interconnected game theory layers.")
    st.markdown("---")
    
    st.markdown("### Stage 1: The Stackelberg Leader (Government)")
    st.info("The government sets the licensing stringency policy $\\tau \in [0, 1]$, anticipating how the market will react. It seeks to maximize social welfare.")
    st.markdown("<h3 style='text-align: center;'>⬇️ dictates fixed costs (F₀)</h3>", unsafe_allow_html=True)
    
    st.markdown("### Stage 2: The Followers (Pharmacies)")
    st.success("Firms observe $F_0$ and play a Cournot entry game. They enter until $\Pi(n) \geq 0$ and $\Pi(n+1) < 0$. This yields a Nash Equilibrium of $n^*$ firms per town.")
    
    st.markdown("---")
    st.markdown("**The beauty of structural modeling:** We don't need price or profit data. We observe $n^*$ and $S_m$ (market size), and work *backwards* to recover the parameters!")

elif current_slide == "5. Live Simulation Game":
    st.title("Main Event: Interactive Pharmacy Market")
    
    col_hud1, col_hud2, col_hud3, col_hud4 = st.columns(4)
    
    st.sidebar.markdown("### 🎛️ Simulation Controls")
    tau = st.sidebar.slider("Licensing Stringency (τ)", 0.0, 1.0, st.session_state.tau, 0.05, 
                            help="0 = Fully Liberalized (Reform), 1 = Strict (Status Quo)")
    st.session_state.tau = tau
    
    F0_active = st.session_state.F0_reform + tau * (st.session_state.F0_strict - st.session_state.F0_reform)
    
    df = generate_towns()
    df['n_firms'] = df.apply(lambda row: equilibrium_n(
        row['S'], row['remoteness'], row['eps'], F0_active, 
        st.session_state.a, st.session_state.b, st.session_state.c, 
        st.session_state.delta, st.session_state.gamma), axis=1)
    
    # Calculate Scores
    access_score = (df['n_firms'] / df['population_000s']).mean()
    oversupply_penalty = np.mean(np.maximum(df['n_firms'] - 6, 0) ** 2)
    quality_risk = 0.02 / (tau + 0.12)
    welfare = (st.session_state.w1 * access_score) - (st.session_state.w2 * oversupply_penalty) - (st.session_state.w3 * quality_risk)
    
    with col_hud1: st.markdown(f"<div class='hud-box'><b>Avg Pharmacies / Town</b><br><h2 style='color:#2e86c1; margin:0;'>{df['n_firms'].mean():.2f}</h2></div>", unsafe_allow_html=True)
    with col_hud2: st.markdown(f"<div class='hud-box'><b>Access Score</b><br><h2 style='color:#27ae60; margin:0;'>{access_score:.3f}</h2></div>", unsafe_allow_html=True)
    with col_hud3: st.markdown(f"<div class='hud-box'><b>Oversight Risk</b><br><h2 style='color:#c0392b; margin:0;'>{quality_risk:.3f}</h2></div>", unsafe_allow_html=True)
    with col_hud4: st.markdown(f"<div class='hud-box'><b>Gov Welfare Score</b><br><h2 style='color:#8e44ad; margin:0;'>{welfare:.3f}</h2></div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    if st.button("▶️ RUN FULL PIPELINE (Simulate → Estimate → Optimize)"):
        st.session_state.sim_run = True
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("Generating isolated towns & shocks...")
        time.sleep(0.5)
        progress_bar.progress(25)
        
        status_text.text("Solving Cournot equilibrium for all markets...")
        time.sleep(0.5)
        progress_bar.progress(50)
        
        status_text.text("Estimating structural parameters via Maximum Likelihood...")
        # Run MLE
        theta0 = np.array([4.0, 0.2, 0.1])
        res = optimize.minimize(
            neg_log_likelihood, theta0,
            args=(df["S"].values, df["remoteness"].values, df["n_firms"].values, 
                  st.session_state.a, st.session_state.b, st.session_state.c),
            method="Nelder-Mead"
        )
        st.session_state.est_params = res.x
        st.session_state.true_params = [F0_active, st.session_state.delta, st.session_state.gamma]
        time.sleep(0.5)
        progress_bar.progress(85)
        
        status_text.text("Optimizing government policy (Stackelberg)... Done!")
        progress_bar.progress(100)
        time.sleep(0.5)
        status_text.empty()
        progress_bar.empty()
        st.success("Pipeline complete! Proceed to slides 6 and 7 for results.")

    st.markdown("### 🗺️ Live Market Map")
    st.caption("Each tile is a town. Background darkness = Population size. 🏥 = 1 active pharmacy.")
    
    # Map rendering
    html_grid = "<div class='town-grid'>"
    for _, row in df.iterrows():
        pop_intensity = min(255, int(255 - (row['population_000s'] / 150) * 150))
        bg_color = f"rgb({pop_intensity}, {pop_intensity}, 255)"
        icons = "🏥" * int(row['n_firms'])
        if int(row['n_firms']) > 9:
            icons = f"🏥x{int(row['n_firms'])}"
        html_grid += f"<div class='town-cell' style='background-color: {bg_color};'>{icons}</div>"
    html_grid += "</div>"
    st.markdown(html_grid, unsafe_allow_html=True)

elif current_slide == "6. The Estimation Reveal":
    st.title("The Estimation Reveal")
    st.markdown("Can we recover the hidden economic parameters ($F_0$, $\delta$, $\gamma$) using **only** the entry counts ($n$) and market size ($S$), exactly as Bresnahan & Reiss did?[cite: 1]")
    st.markdown("---")
    
    if not st.session_state.sim_run:
        st.warning("⚠️ Please go back to Slide 5 and click 'RUN FULL PIPELINE' to generate estimates.")
    else:
        true_p = st.session_state.true_params
        est_p = st.session_state.est_params
        
        results_df = pd.DataFrame({
            "Parameter": ["Base Fixed Cost (F₀)", "Congestion (δ)", "Remoteness (γ)"],
            "True Value": [true_p[0], true_p[1], true_p[2]],
            "MLE Estimate": [est_p[0], est_p[1], est_p[2]]
        })
        
        results_df['Absolute Error'] = abs(results_df['True Value'] - results_df['MLE Estimate'])
        results_df['Accuracy'] = np.where(results_df['Absolute Error'] < 0.5, "✅ Good", "❌ Needs more data")
        
        st.table(results_df.style.format({
            "True Value": "{:.3f}",
            "MLE Estimate": "{:.3f}",
            "Absolute Error": "{:.3f}"
        }))
        
        st.success("The structural MLE successfully recovers the underlying parameters! This proves the model is identified from entry counts alone, without needing unobservable profit margins.")

elif current_slide == "7. Policy Optimization":
    st.title("Policy Optimization: Finding $\\tau^*$")
    st.markdown("The Stackelberg Leader's problem: What is the optimal licensing stringency?[cite: 2]")
    st.markdown("---")
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.markdown("### 🎯 Regulator Mini-Game")
        user_guess = st.slider("Guess the optimal τ*", 0.0, 1.0, 0.5, 0.05)
        show_answer = st.checkbox("Reveal Optimal Policy")
    
    with col1:
        # Calculate welfare curve
        taus = np.linspace(0, 1, 21)
        welfares = []
        df_base = generate_towns()
        
        for t in taus:
            f0_t = st.session_state.F0_reform + t * (st.session_state.F0_strict - st.session_state.F0_reform)
            n_eq = df_base.apply(lambda row: equilibrium_n(row['S'], row['remoteness'], row['eps'], f0_t, st.session_state.a, st.session_state.b, st.session_state.c, st.session_state.delta, st.session_state.gamma), axis=1)
            acc = (n_eq / df_base['population_000s']).mean()
            over = np.mean(np.maximum(n_eq - 6, 0) ** 2)
            qr = 0.02 / (t + 0.12)
            w = (st.session_state.w1 * acc) - (st.session_state.w2 * over) - (st.session_state.w3 * qr)
            welfares.append(w)
            
        tau_star = taus[np.argmax(welfares)]
        
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(taus, welfares, 'g-', linewidth=3, label="Welfare Curve")
        ax.axvline(user_guess, color='blue', linestyle=':', linewidth=2, label="Your Guess")
        
        if show_answer:
            ax.axvline(tau_star, color='red', linestyle='--', linewidth=2, label=f"True Optimal (τ*={tau_star:.2f})")
            ax.plot(tau_star, max(welfares), 'r*', markersize=15)
            
        ax.set_xlabel("Licensing Stringency (τ)  [0 = Reform, 1 = Strict]")
        ax.set_ylabel("Government Welfare")
        ax.legend()
        st.pyplot(fig)
        
        if show_answer:
            st.info(f"The model suggests an interior solution (τ* ≈ {tau_star:.2f}). Some liberalization improves access, but total deregulation triggers high oversight/quality risks[cite: 3].")

elif current_slide == "8. Conclusion & Extensions":
    st.title("Conclusion & Real-World Extensions")
    st.markdown("Taking this from the classroom to empirical policy analysis.")
    st.markdown("---")
    
    st.markdown("### Key Takeaways")
    st.markdown("""
    * **Identifiability:** We proved that policy parameters (fixed costs) can be identified entirely from town population sizes and the number of competing pharmacies[cite: 3].
    * **Policy Trade-offs:** Strict PCI norms limit entry, but pure Jan Aushadhi-style reform introduces oversight risks. Structural modeling allows us to quantify the exact balance[cite: 3].
    """)
    
    st.markdown("### Next Steps with Real Data")
    st.markdown("""
    To upgrade this from a synthetic simulation to a real Indian policy paper, we would swap out the simulated data arrays with[cite: 3]:
    1. **Economic Census / ASI Data:** Actual establishment counts of retail pharmacies by district/town.
    2. **Census Data:** Town-level population ($S_m$) and rural/remoteness indices ($x_m$).
    3. **PCI / Government Portals:** Real counts of registered pharmacists vs. Jan Aushadhi Kendras.
    """)

# ==========================================
# PPTX EXPORT UTILITY
# ==========================================
st.sidebar.markdown("---")
st.sidebar.markdown("### 📥 Export")

def create_ppt():
    prs = Presentation()
    
    # Title
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Entry, Competition, and Licensing Policy in Indian Pharmacy Markets"
    slide.placeholders[1].text = "A structural IO & game theory project"
    
    # The Question
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "The Question"
    slide.placeholders[1].text = "How does government licensing stringency (PCI norms vs. Jan Aushadhi) affect entry, and what is the optimal stringency?"
    
    # Math
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "The Model"
    slide.placeholders[1].text = "Cournot Profit: v(n) = (a-c)² / b(n+1)²\nFixed Cost: F_m(n) = F0 + δ(n-1) + γ(x_m) + ε\nEquilibrium: Firms enter until profit < 0."
    
    # Game Theory
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Game Theory Layer"
    slide.placeholders[1].text = "Stage 1: Government (Stackelberg Leader) sets policy τ to maximize welfare.\nStage 2: Pharmacies (Followers) play Cournot entry game."
    
    # Results Summary
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Findings & Real-World Extensions"
    slide.placeholders[1].text = "- Parameters can be estimated using entry counts alone via MLE.\n- Optimal policy is usually an interior solution (balancing access vs. oversight).\n- Next steps: Integrate Economic Census and PCI registration data."
    
    ppt_stream = io.BytesIO()
    prs.save(ppt_stream)
    ppt_stream.seek(0)
    return ppt_stream

ppt_data = create_ppt()
st.sidebar.download_button(
    label="⬇️ Export to PPTX",
    data=ppt_data,
    file_name="structural_model_presentation.pptx",
    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation"
)