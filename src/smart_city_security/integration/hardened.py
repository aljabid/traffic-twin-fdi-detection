from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from smart_city_security.digital_twin.motion_twin import Noise
from smart_city_security.integration.context_attack import Context, make_lane, run_lanes, size
from smart_city_security.integration.sota_baselines import plausibility
from smart_city_security.integration.supervised_baseline import TARGET_FPR
from smart_city_security.iot_sim.adversary import ATTACKS, REHEARSAL_ATTACKS, AdversarialCampaign
from smart_city_security.schemas import Telemetry


def successors(messages: Sequence[Telemetry], falsified: Sequence[bool]) -> np.ndarray:
    last: dict[str, bool] = {}
    out = np.zeros(len(messages), dtype=bool)
    for i, (m, lie) in enumerate(zip(messages, falsified, strict=True)):
        out[i] = not lie and last.get(m.device_id, False)
        last[m.device_id] = lie
    return out


def rehearse(inner: Sequence[Telemetry], *, seed: int, noise: dict[str, Noise], steps: int = 1,
             strength: float = 0.6) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    lies, genuine, lie_devices, genuine_devices = [], [], [], []
    for family in REHEARSAL_ATTACKS:
        campaign = AdversarialCampaign(seed + 40_000).run(
            list(inner), attack=ATTACKS[family], attack_ratio=0.15, strength=strength, mode="replace")
        context = Context(noise, steps)
        views = [context.commit(m) for m in campaign.messages]
        falsified = [campaign.labels[m.message_id].label == "attack" for m in campaign.messages]
        after = successors(campaign.messages, falsified)
        for m, view, lie, follows in zip(campaign.messages, views, falsified, after, strict=True):
            if lie:
                lies.append(view)
                lie_devices.append(m.device_id)
            elif follows:
                genuine.append(view)
                genuine_devices.append(m.device_id)
    return np.vstack(lies), lie_devices, np.vstack(genuine), genuine_devices


class HardenedForest:

    name = "hardened"

    def __init__(self, inner: Sequence[Telemetry], noise: dict[str, Noise], columns: Sequence[int], seed: int, *,
                 rounds: int = 0, target_fpr: float = TARGET_FPR, strength: float = 0.6) -> None:
        self.columns = list(columns)
        context = Context(noise)
        benign = np.vstack([context.commit(m) for m in inner])
        lies, _, genuine, _ = rehearse(inner, seed=seed, noise=noise, strength=strength)
        self._fit(benign, genuine, lies, seed, target_fpr)
        for turn in range(1, rounds + 1):
            lanes = [make_lane(family, [], inner, seed=seed + 50_000 + turn, noise=noise, strength=strength,
                               innovations=False)
                     for family in REHEARSAL_ATTACKS]
            run_lanes(lanes, inner, self)
            for lane in lanes:
                views = np.vstack(lane.views)
                falsified = np.asarray([m.message_id in lane.used for m in lane.messages], dtype=bool)
                real = np.asarray([lie and size(lane.used[m.message_id]) > 0.0
                                   for m, lie in zip(lane.messages, falsified, strict=True)])
                lies = np.vstack([lies, views[real]])
                genuine = np.vstack([genuine, views[successors(lane.messages, list(real)) & np.logical_not(falsified)]])
            self._fit(benign, genuine, lies, seed, target_fpr)

    def _rows(self, features: np.ndarray) -> np.ndarray:
        return plausibility(features[:, self.columns])

    def _fit(self, benign: np.ndarray, genuine: np.ndarray, lies: np.ndarray, seed: int, target_fpr: float) -> None:
        x = self._rows(np.vstack([benign, genuine, lies]))
        y = np.concatenate([np.zeros(len(benign) + len(genuine)), np.ones(len(lies))])
        self.model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                                            oob_score=True, random_state=seed, n_jobs=1).fit(x, y)
        scores = np.nan_to_num(self.model.oob_decision_function_[: len(benign), 1])
        self.threshold = float(np.quantile(scores, 1.0 - target_fpr))

    def proba(self, features: np.ndarray) -> np.ndarray:
        scores: np.ndarray = self.model.predict_proba(self._rows(features))[:, 1]
        return scores

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = self.proba(features)
        return scores > self.threshold, scores
