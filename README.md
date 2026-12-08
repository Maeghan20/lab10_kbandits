# Lab Exercise 10 — Implement K-Armed Bandit

**Course:** MAI511-2 Advanced Machine Learning  
**Program:** I MSc AIML  
**Submission folder:** `Maeghan_XXX_Lab10`  
**Replace `XXX` with the last three digits of your register number before submission.**

## Contents
- `app.py` — Streamlit dashboard with the required experiment and visualizations.
- `notebooks/Lab10_K_Armed_Bandit.ipynb` — complete implementation, experiment, plots, and analysis.
- `bandit_lab/bandit.py` — reusable environment, agent, and simulation implementation.
- `requirements.txt` — dependencies.

## Run the Streamlit app
Open a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens in your browser. The default experiment uses 2,000 independent bandit problems and 1,000 steps, as required. You can reduce the number of problems while exploring, then restore 2,000 for the final demonstration.

## Run the notebook
Open the notebook in Jupyter or VS Code. Install dependencies first:

```bash
python -m pip install -r requirements.txt
```

Run all cells from top to bottom. The notebook fixes the random seed and produces both required plots. The default full experiment follows the question exactly.

## Method
- 10 arms; each problem has independently sampled true action values from `N(0, 1)`.
- A reward from arm `a` is sampled from `N(q*(a), 1)`.
- Three agents: greedy (`epsilon=0`), epsilon-greedy (`0.01`), and epsilon-greedy (`0.1`).
- All agents use sample-average incremental updates: `Q <- Q + (R-Q)/N(a)`.
- Ties in estimated action values are broken randomly.
- The same set of underlying bandit problems is used for all three agents, while each agent has its own reproducible random stream.

## Self-learning extension
The dashboard and notebook include a non-stationary experiment. The true action values drift by a small Gaussian random walk after each step. It compares sample-average learning with a constant step size (`alpha=0.1`) under epsilon-greedy action selection. This demonstrates why a constant step size can adapt faster when the reward distribution changes over time.

## Expected theoretical interpretation
For a stationary 10-arm problem, once estimates have learned the true action values, epsilon-greedy selects the optimal arm with probability approximately:

`1 - epsilon + epsilon/10`

So the limiting percentages are approximately:
- epsilon 0.01: **99.1%**
- epsilon 0.1: **91.0%**

The greedy agent has no deliberate exploration. Early random rewards can make a suboptimal arm look best, after which it may keep selecting that arm and fail to discover better alternatives.
