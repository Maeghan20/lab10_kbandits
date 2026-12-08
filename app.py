import matplotlib.pyplot as plt
import streamlit as st
from bandit_lab.bandit import run_stationary_experiment, run_nonstationary_comparison

st.set_page_config(page_title="10-Armed Bandit Lab", page_icon="🎰", layout="wide")
st.title("Lab Exercise 10 — K-Armed Bandit")
st.caption("MAI511-2 · Advanced Machine Learning · I MSc AIML")
st.markdown(
    "A reproducible 10-armed Gaussian bandit experiment comparing "
    "greedy and epsilon-greedy action selection."
)

with st.sidebar:
    st.header("Experiment settings")
    problems = st.number_input("Independent bandit problems", 100, 5000, 2000, 100)
    steps = st.number_input("Time steps per problem", 100, 2000, 1000, 100)
    seed = st.number_input("Random seed", 0, 999999, 42, 1)
    run_button = st.button("Run required experiment", type="primary", use_container_width=True)
    st.caption("Use 2,000 problems and 1,000 steps for the exact lab setup.")

if "stationary_results" not in st.session_state:
    st.session_state.stationary_results = None
if run_button or st.session_state.stationary_results is None:
    with st.spinner("Running independent bandit simulations..."):
        st.session_state.stationary_results = run_stationary_experiment(
            int(problems), int(steps), 10, int(seed)
        )
        st.session_state.run_settings = (int(problems), int(steps), int(seed))

results = st.session_state.stationary_results
settings = st.session_state.run_settings
st.success(f"Completed: {settings[0]:,} problems × {settings[1]:,} steps · seed {settings[2]}")

tab1, tab2, tab3 = st.tabs(["Required experiment", "Interpretation & viva", "Self-learning extension"])

with tab1:
    st.subheader("1. Average reward vs. time steps")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, values in results.items():
        ax.plot(values["average_reward"], label=name, linewidth=1.7)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Average reward")
    ax.set_title("Average reward over time")
    ax.legend()
    ax.grid(alpha=0.25)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("2. Percentage of optimal action vs. time steps")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, values in results.items():
        ax.plot(values["optimal_action_pct"], label=name, linewidth=1.7)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Optimal action selected (%)")
    ax.set_title("Percentage of optimal action over time")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(alpha=0.25)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Final-step comparison")
    cols = st.columns(3)
    for col, (name, values) in zip(cols, results.items()):
        col.metric(name, f"{values['optimal_action_pct'][-1]:.1f}% optimal")
        col.caption(f"Final average reward: {values['average_reward'][-1]:.3f}")

with tab2:
    st.subheader("What the results mean")
    st.markdown("""
**Why can greedy get stuck?** Initially every estimated action value is zero. Random
early rewards can make one suboptimal arm appear best. A purely greedy agent then
keeps selecting the arm with the largest current estimate. Because it does not
deliberately explore other arms, it may never collect enough evidence to correct
that early mistake.

**Why does ε = 0.01 start slower but do better later?** With ε = 0.1, the agent
explores more often, so it discovers good arms sooner but also spends more steps
on random arms. With ε = 0.01, exploration is less frequent, so discovery can be
slower; after estimates improve, it wastes fewer steps exploring and therefore
has a higher long-run optimal-action percentage.

**Asymptotic optimal-action percentage:** Once estimates are accurate, epsilon-greedy
chooses the optimal arm during exploitation and chooses uniformly at random during
exploration. For 10 arms this is approximately
`(1 − ε) + ε/10`.

- ε = 0.01: `0.99 + 0.001 = 0.991` → **99.1%**
- ε = 0.1: `0.90 + 0.01 = 0.91` → **91.0%**

These are theoretical limiting values under the stationary testbed assumptions.
The finite simulation may fluctuate around them. The greedy agent has no general
guarantee of reaching 100% because it can permanently miss the best arm.
""")
    st.subheader("Viva checkpoints")
    with st.expander("What is a multi-armed bandit?"):
        st.write("A sequential decision problem where an agent repeatedly chooses among actions (arms), observes a reward, and learns which action gives the highest expected reward.")
    with st.expander("What is the exploration–exploitation trade-off?"):
        st.write("Exploration gathers information about less-tried actions. Exploitation selects the action currently believed to be best.")
    with st.expander("Why use an incremental update?"):
        st.code("Q_new = Q_old + (reward - Q_old) / N(action)", language="python")
        st.write("It updates the sample mean without storing all past rewards. The step size is 1/N(action).")
    with st.expander("Why break ties randomly?"):
        st.write("At the start all estimates are equal. Random tie-breaking prevents a fixed preference for the first arm.")

with tab3:
    st.subheader("Self-learning: non-stationary bandits")
    st.markdown("""
In a non-stationary environment, the true value of each arm changes over time.
Here, each arm value follows a small Gaussian random walk after every step.
A sample average gives older rewards decreasing influence only very slowly.
A constant step size gives recent rewards more influence and can adapt faster.
""")
    ext_n = st.slider("Problems for extension", 100, 1000, 500, 100)
    ext_steps = st.slider("Steps for extension", 200, 1500, 1000, 100)
    ext_seed = st.number_input("Extension seed", 0, 999999, 2026, 1)
    if st.button("Run non-stationary comparison"):
        with st.spinner("Running non-stationary experiment..."):
            ext = run_nonstationary_comparison(
                ext_n, ext_steps, 10, epsilon=0.1, alpha=0.1, seed=int(ext_seed)
            )
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for name, values in ext.items():
            ax.plot(values["average_reward"], label=name)
        ax.set_xlabel("Time step")
        ax.set_ylabel("Average reward")
        ax.set_title("Non-stationary testbed: average reward")
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.info("Compare the curves: constant step-size learning can track changes better because it does not let very old rewards dominate its estimates.")
