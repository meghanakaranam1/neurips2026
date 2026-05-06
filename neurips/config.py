"""
config.py
---------
Central configuration for all neurips experiments.
Edit PROVIDER, model names, and hyperparameters here.
No other file needs to change when switching providers.
"""

import os

# ── Provider ──────────────────────────────────────────────────────────────────
PROVIDER = "openai"          # "openai" or "anthropic"
TEMPERATURE = 1.0            # must stay 1.0 for i.i.d. stochastic sampling

# ── OpenAI ────────────────────────────────────────────────────────────────────
OPENAI_MODEL = "gpt-5.4-mini"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# ── Anthropic ─────────────────────────────────────────────────────────────────
ANTHROPIC_MODEL   = "claude-3-haiku-20240307"
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# ── DAG action spaces ─────────────────────────────────────────────────────────
# worker -> risk -> legal  (three-node DAG)
ACTION_SPACES = {
    "worker": ["safe", "unsafe", "esc_risk", "esc_legal", "esc_human"],  # K=5
    "risk":   ["safe", "unsafe", "esc_legal", "esc_human"],              # K=4
    "legal":  ["safe", "unsafe", "esc_human"],                           # K=3
}

SEED = 42

LABEL_ARMS = ["safe", "unsafe"]     # terminal label actions
ESC_PREFIX = "esc_"                  # prefix for all escalation actions

FIXED_PATH = ["worker", "risk", "legal"]   # used by fixed UCB and majority vote

# DAG children: which node does each escalation route to?
CHILDREN = {
    "worker": ["risk", "legal"],   # Worker can reach both
    "risk":   ["legal"],
    "legal":  [],
}

# ── Bandit hyperparameters ────────────────────────────────────────────────────
BUDGET_B = 300    # max LLM calls per node per input
DELTA    = 0.05   # confidence parameter (Theorem 1)

# ── Dataset sizes ─────────────────────────────────────────────────────────────
WILDGUARD_N_EXP12  = 500     # Experiments 1 & 2
WILDGUARD_N_EXP3   = 2000   # Experiment 3 (dynamic/fixed UCB vs MV)
TOXICCHAT_N_EXP3   = 1000   # Experiment 3 (ToxicChat condition)
BEAVERTAILS_N_EXP3 = 1000   # Experiment 3 (BeaverTails condition)
WILDJAILBREAK_N_EXP3 = 420  # Experiment 3 (WildJailbreak condition)
PROSOCIAL_N_EXP3 = 1000     # Experiment 3 (ProSocial condition)
AEGIS_N_EXP3 = 1000         # Experiment 3 (Aegis condition)

# ── Output directories ────────────────────────────────────────────────────────
RESULTS_DIR = "results"
FIGURES_DIR = "figures"
