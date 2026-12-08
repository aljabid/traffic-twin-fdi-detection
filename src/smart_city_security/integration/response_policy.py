from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

TRUSTED, WATCHED, CHALLENGED, SUSPENDED, REVOKED = range(5)
STATE_NAMES = ("trusted", "watched", "challenged", "suspended", "revoked")
TRIGGERS = ("count", "cusum")
RESPONSES = ("none", "permanent", "temporary", "graduated")
_NEVER = -10**9


@dataclass(frozen=True, slots=True)
class Policy:
    trigger: str = "cusum"
    response: str = "graduated"
    limit: float = 5.0
    window: int = 5
    watch_fraction: float = 0.5
    challenge_s: int = 2
    challenges_allowed: int = 1
    suspend_s: int = 300
    suspensions_allowed: int = 2
    memory_s: int = 1800
    cusum_cap: float = 3.0
    forgiveness: float = 1.0

    def __post_init__(self) -> None:
        if self.trigger not in TRIGGERS or self.response not in RESPONSES:
            raise ValueError("unknown trigger or response")
        if self.limit <= 0 or self.window < 1 or self.forgiveness <= 0:
            raise ValueError("limit, window and forgiveness must be positive")

    @property
    def name(self) -> str:
        return "none" if self.response == "none" else f"{self.trigger}-{self.response}"

    def with_limit(self, limit: float) -> Policy:
        return replace(self, limit=limit)


@dataclass(slots=True)
class Outcome:
    states: np.ndarray
    challenges: np.ndarray
    handshakes: np.ndarray


class Responder:

    def __init__(self, policy: Policy, devices: int, *, pass_compromised: float = 0.0, pass_honest: float = 0.99,
                 seed: int = 0, checks: int = 1) -> None:
        self.policy, self.pass_compromised, self.pass_honest = policy, pass_compromised, pass_honest
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(devices, dtype=np.int8)
        self.suspicion = np.zeros((checks, devices))
        self.recent = np.zeros((policy.window, devices))
        self.until = np.zeros(devices, dtype=np.int64)
        self.last_challenge = np.full(devices, _NEVER, dtype=np.int64)
        self.passed = np.zeros(devices, dtype=np.int64)
        self.suspensions = np.zeros(devices, dtype=np.int64)
        self.challenges = np.zeros(devices, dtype=np.int64)
        self.handshakes = np.zeros(devices, dtype=np.int64)
        self.graduated = policy.response == "graduated"

    def _clear(self, mask: np.ndarray) -> None:
        self.suspicion[:, mask] = 0.0
        self.recent[:, mask] = 0.0

    def _suspend(self, mask: np.ndarray, now: int) -> None:
        if self.graduated:
            final = mask & (self.suspensions >= self.policy.suspensions_allowed)
            self.state[final] = REVOKED
            mask = mask & ~final
        self.state[mask] = SUSPENDED
        self.until[mask] = now + self.policy.suspend_s
        self.suspensions[mask] += 1

    def begin(self, t: int, compromised: np.ndarray) -> np.ndarray:
        luck = self.rng.random(len(self.state))
        ended = (self.state == SUSPENDED) & (t >= self.until)
        if ended.any():
            self.state[ended] = WATCHED if self.graduated else TRUSTED
            self.handshakes[ended] += 1
            self._clear(ended)
        tested = (self.state == CHALLENGED) & (t >= self.until)
        if tested.any():
            ok = tested & (luck < np.where(compromised, self.pass_compromised, self.pass_honest))
            self.state[ok] = WATCHED
            recently = t - self.last_challenge <= self.policy.memory_s
            self.passed[ok] = np.where(recently, self.passed + 1, 1)[ok]
            self.last_challenge[ok] = t
            self.handshakes[ok] += 1
            self._clear(ok)
            self._suspend(tested & ~ok, t)
        return self.state.copy()

    def end(self, t: int, evidence: np.ndarray) -> None:
        policy = self.policy
        if policy.response == "none":
            return
        heard = self.state <= WATCHED
        if policy.trigger == "count":
            self.recent[t % policy.window] = np.where(heard, evidence, 0.0)
            level = self.recent.sum(axis=0)
        else:
            change = np.where(evidence < 0, policy.forgiveness * evidence, evidence)
            added = np.clip(self.suspicion + change, 0.0, policy.cusum_cap * policy.limit)
            self.suspicion = np.where(heard, added, self.suspicion)
            level = self.suspicion.max(axis=0)
        over = heard & (level >= policy.limit)
        if self.graduated:
            watch = level >= policy.watch_fraction * policy.limit
            self.state[heard & ~over & watch] = WATCHED
            self.state[(self.state == WATCHED) & (level <= 0.0)] = TRUSTED
            used_up = (self.passed >= policy.challenges_allowed) & (t - self.last_challenge <= policy.memory_s)
            ask = over & ~used_up
            self.state[ask] = CHALLENGED
            self.until[ask] = t + 1 + policy.challenge_s
            self.challenges[ask] += 1
            self._suspend(over & used_up, t + 1)
        elif policy.response == "permanent":
            self.state[over] = REVOKED
        else:
            self._suspend(over, t + 1)


def simulate(policy: Policy, evidence: np.ndarray, compromised: np.ndarray, *, pass_compromised: float = 0.0,
             pass_honest: float = 0.99, seed: int = 0) -> Outcome:
    seconds, devices = evidence.shape[0], evidence.shape[-1]
    checks = evidence.shape[1] if evidence.ndim == 3 else 1
    evidence = np.nan_to_num(evidence)
    responder = Responder(policy, devices, pass_compromised=pass_compromised, pass_honest=pass_honest,
                          seed=seed, checks=checks)
    states = np.empty((seconds, devices), dtype=np.int8)
    for t in range(seconds):
        states[t] = responder.begin(t, compromised[t])
        responder.end(t, evidence[t])
    return Outcome(states, responder.challenges, responder.handshakes)


def weights(states: np.ndarray, watched: float = 0.5) -> np.ndarray:
    table = np.array([1.0, watched, 0.0, 0.0, 0.0])
    given: np.ndarray = table[states]
    return given


def measure(outcome: Outcome, compromised: np.ndarray, attacked: np.ndarray) -> dict[str, Any]:
    states = outcome.states
    ever = compromised.any(axis=0)
    honest = ~ever
    honest_states = states[:, honest]
    hours = honest_states.size / 3600.0
    used = states <= WATCHED
    result: dict[str, Any] = {
        "honest_device_hours": hours,
        "honest_service_loss": float(np.mean(~used[:, honest])) if honest.any() else float("nan"),
        "honest_watched": float(np.mean(honest_states == WATCHED)) if honest.any() else float("nan"),
        "honest_ever_suspended": float(np.mean((honest_states >= SUSPENDED).any(axis=0))) if honest.any() else float("nan"),
        "honest_revoked": float(np.mean(honest_states[-1] == REVOKED)) if honest.any() else float("nan"),
        "honest_challenges_per_hour": float(outcome.challenges[honest].sum() / hours) if hours else float("nan"),
        "honest_handshakes_per_hour": float(outcome.handshakes[honest].sum() / hours) if hours else float("nan"),
    }
    if not ever.any():
        return result
    start = compromised.argmax(axis=0)[ever]
    stopped = (states[:, ever] >= SUSPENDED) & compromised[:, ever]
    contained = stopped.any(axis=0)
    delay = np.where(contained, stopped.argmax(axis=0) - start, np.inf)
    accepted = (attacked & used)[:, ever].sum()
    sent = attacked[:, ever].sum()
    result.update({
        "compromised_devices": int(ever.sum()),
        "contained_60s": float(np.mean(delay <= 60)), "contained_300s": float(np.mean(delay <= 300)),
        "contained_ever": float(np.mean(contained)),
        "median_delay_s": float(np.median(delay)),
        "exposure": float(accepted / sent) if sent else 0.0,
        "compromised_time_in_use": float(used[:, ever][compromised[:, ever]].mean()),
    })
    return result
