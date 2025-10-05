"""
Reinforcement‑learning based escalation and synthetic augmentation policies.

``RLEscalationAgent`` implements a simple Q‑learning algorithm to choose
between actions (OBSERVE, REVIEW, ESCALATE) based on predicted risk and
uncertainty. It supports different profiles controlling exploration and reward
shaping:

* ``original`` – the baseline behaviour with moderate exploration.
* ``conservative`` – less exploration and discourages escalation when unsure.
* ``aggressive`` – more exploration and incentivizes escalation of high‑risk cases.

``SyntheticRLController`` decides whether to use synthetic augmentation
depending on observed changes in validation accuracy.
"""
import random
import numpy as np
import os


class RLEscalationAgent:
    """Q‑learning agent that recommends escalation actions for CTG cases."""
    def __init__(self, actions=("OBSERVE", "REVIEW", "ESCALATE"), lr=0.1, gamma=0.9, eps=0.1, profile: str = "original"):
        self.actions = actions
        self.lr = lr
        self.gamma = gamma
        self.eps = eps
        self.profile = profile.lower()
        # Adjust exploration and learning rates based on profile
        if self.profile == "conservative":
            # Less exploration, slower updates
            self.eps = min(self.eps, 0.05)
            self.lr = min(self.lr, 0.05)
        elif self.profile == "aggressive":
            # More exploration, faster updates
            self.eps = max(self.eps, 0.2)
            self.lr = max(self.lr, 0.2)
        self.q_table: dict = {}
        # Load persisted Q-table if exists
        if os.path.exists("outputs/rl_q_table.npy"):
            try:
                self.q_table = np.load("outputs/rl_q_table.npy", allow_pickle=True).item()
            except Exception as e:
                print("Warning: could not load q_table:", e)
                self.q_table = {}

    def _state(self, fused: np.ndarray, unc: float) -> tuple:
        risk = fused.argmax()
        conf = round(fused.max(), 1)
        u_bin = int(unc * 5)
        return (risk, conf, u_bin)

    def recommend(self, fused: np.ndarray, unc: np.ndarray, true_labels: np.ndarray | None = None, train: bool = False):
        out = []
        for i, (p, u) in enumerate(zip(fused, unc)):
            s = self._state(p, u)
            if s not in self.q_table:
                self.q_table[s] = {a: 0.0 for a in self.actions}
            # ε‑greedy action selection
            if random.random() < self.eps:
                a = random.choice(self.actions)
            else:
                a = max(self.q_table[s], key=self.q_table[s].get)
            out.append((a, 1 - u, f"risk={p}, unc={u:.2f}"))
            if train and true_labels is not None:
                r = self._reward(a, np.argmax(p), true_labels[i])
                old = self.q_table[s][a]
                best_next = max(self.q_table[s].values())
                self.q_table[s][a] = old + self.lr * (r + self.gamma * best_next - old)
        # Persist Q-table
        os.makedirs("outputs", exist_ok=True)
        np.save("outputs/rl_q_table.npy", self.q_table)
        return out

    def _reward(self, action: str, pred: int, true: int) -> float:
        """Compute a reward for a given action and outcome based on profile."""
        if self.profile == "aggressive":
            if action == "ESCALATE":
                return +15 if true == 2 else -3
            if action == "OBSERVE":
                return -20 if true == 2 else +2
            if action == "REVIEW":
                return +1
        elif self.profile == "conservative":
            if action == "ESCALATE":
                return +5 if true == 2 else -10
            if action == "OBSERVE":
                return -10 if true == 2 else +5
            if action == "REVIEW":
                return +3
        else:  # original
            if action == "ESCALATE":
                return +10 if true == 2 else -5
            if action == "OBSERVE":
                return -15 if true == 2 else +3
            if action == "REVIEW":
                return +2
        return 0.0


class SyntheticRLController:
    """RL controller to decide whether to use synthetic augmentation."""
    def __init__(self):
        self.q = {"use": 0, "skip": 0}
        if os.path.exists("outputs/synth_rl.npy"):
            try:
                self.q = np.load("outputs/synth_rl.npy", allow_pickle=True).item()
            except Exception as e:
                print("Warning: could not load synth_rl:", e)
                self.q = {"use": 0, "skip": 0}

    def choose(self) -> str:
        return "use" if self.q.get("use", 0) >= self.q.get("skip", 0) else "skip"

    def update(self, acc_real: float, acc_synth: float) -> None:
        if acc_synth > acc_real:
            self.q["use"] += 1
        else:
            self.q["use"] -= 1
            self.q["skip"] += 1
        os.makedirs("outputs", exist_ok=True)
        np.save("outputs/synth_rl.npy", self.q)