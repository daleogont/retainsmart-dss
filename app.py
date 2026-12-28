from dataclasses import replace

import pandas as pd
import streamlit as st

import retention_knapsack as rk

st.set_page_config(page_title="RetainSmartDSS", layout="wide")
st.title("RetainSmartDSS: Retention Budget Optimiser")
st.caption("Which customers should get a retention offer under a fixed budget?")


@st.cache_data
def load():
    return rk.load_customers("churn_probabilities.csv")[0]


# ---------- Sidebar: decision inputs ----------
d = rk.DEFAULTS
start = int(st.query_params.get("budget", 25_000))
st.sidebar.header("Assumptions")
budget = st.sidebar.slider("Retention budget ($)", 5_000, 150_000, start, step=5_000,
                           format="$%d")
success = st.sidebar.slider("Success rate (would-be churner stays)", 0.10, 0.50,
                            d.success_rate, step=0.05)
contact = st.sidebar.slider("Contact cost per customer ($)", 0, 30, int(d.contact_cost))
discount = st.sidebar.slider("Discount on monthly bill (%)", 0, 40,
                             int(d.discount_rate * 100), step=5) / 100
st.sidebar.caption("Economic values are illustrative assumptions, not estimated from data.")


@st.cache_data
def solve(budget, success, contact, discount):
    a = replace(d, success_rate=success, contact_cost=contact, discount_rate=discount)
    df = load()
    best = rk.optimise_budget(df, budget, assumptions=a)
    comp = rk.compare_strategies(df, budget, assumptions=a, n_sims=1_000, n_random=50)
    return best, comp


with st.spinner("Optimising..."):
    best, comp = solve(budget, success, contact, discount)

# ---------- KPIs ----------
c1, c2, c3 = st.columns(3)
c1.metric("Customers targeted", f"{best['targeted']:,}")
c2.metric("Spend", f"${best['spend']:,.0f}", help=f"Budget: ${budget:,}")
c3.metric("Expected net benefit", f"${best['expected_net_benefit']:,.0f}")
if best["spend"] < budget - 1_000:
    st.info("Not the whole budget is spent: every remaining customer would cost more "
            "than they are expected to bring back.")

# ---------- Strategy comparison ----------
left, right = st.columns([3, 2])
with left:
    st.subheader("Strategy comparison")
    st.bar_chart(comp.set_index("strategy")["expected_net"].rename("Expected net benefit ($)"),
                 color="#257de0", horizontal=True)
with right:
    st.subheader("Risk (Monte Carlo)")
    table = comp[["strategy", "expected_net", "mc_p5", "prob_loss"]].rename(
        columns={"strategy": "Strategy", "targeted": "Targeted", "spend": "Spend",
                 "expected_net": "Expected net", "mc_p5": "Worst 5%",
                 "prob_loss": "P(loss)"})
    money = lambda v: f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"
    st.dataframe(table.style.format({"Expected net": money, "Worst 5%": money,
                                     "P(loss)": "{:.0%}"}),
                 hide_index=True, width="stretch")
    st.caption(f"Monte Carlo varies the success rate between "
               f"{d.success_range[0]:.0%} and {d.success_range[1]:.0%}.")

# ---------- Target list ----------
st.subheader("Target list (Optimiser)")
targets = best["customers"][["customerID", "Contract", "tenure", "MonthlyCharges",
                             "churn_probability", "customer_value", "cost",
                             "net_benefit"]].round(2)
st.dataframe(targets, hide_index=True, width="stretch", height=350)
st.download_button("Download target list (CSV)", targets.to_csv(index=False),
                   "target_list.csv", "text/csv")
