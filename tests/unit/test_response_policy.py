import numpy as np
import pytest

from smart_city_security.integration.response_policy import (
    CHALLENGED,
    REVOKED,
    SUSPENDED,
    TRUSTED,
    WATCHED,
    Policy,
    measure,
    simulate,
    weights,
)


def column(values, length=100):
    out = np.zeros((length, 1))
    out[: len(values), 0] = values
    return out


def run(policy, evidence, bad=False, **options):
    compromised = np.full(evidence.shape, bad)
    return simulate(policy, evidence, compromised, **options)


def test_first_alarm_revokes_for_good_from_the_next_message():
    outcome = run(Policy("count", "permanent", limit=1, window=1), column([0, 0, 1]))
    assert outcome.states[2, 0] == TRUSTED
    assert (outcome.states[3:, 0] == REVOKED).all()


def test_count_needs_enough_flags_in_the_window():
    policy = Policy("count", "permanent", limit=3, window=5)
    assert run(policy, column([1, 0, 0, 1, 0, 0, 1])).states[-1, 0] == TRUSTED
    assert run(policy, column([1, 0, 1, 0, 1])).states[-1, 0] == REVOKED


def test_temporary_suspension_ends_and_costs_one_handshake():
    outcome = run(Policy("count", "temporary", limit=1, window=1, suspend_s=10), column([1]))
    assert (outcome.states[1:11, 0] == SUSPENDED).all()
    assert (outcome.states[11:, 0] == TRUSTED).all()
    assert outcome.handshakes.tolist() == [1]


def test_cusum_accumulates_weak_evidence_and_forgives():
    policy = Policy("cusum", "permanent", limit=5)
    assert run(policy, column([1] * 5)).states[5, 0] == REVOKED
    assert run(policy, column([1, 1, -5] * 20)).states[-1, 0] == TRUSTED


def test_honest_device_passes_the_challenge_and_returns_to_trusted():
    policy = Policy("cusum", "graduated", limit=4, challenge_s=2)
    outcome = run(policy, column([2, 2, 0, 0, 0, -1]), pass_honest=1.0)
    states = outcome.states[:, 0].tolist()
    assert states[:8] == [TRUSTED, WATCHED, CHALLENGED, CHALLENGED, WATCHED, TRUSTED, TRUSTED, TRUSTED]
    assert outcome.challenges.tolist() == [1]
    assert (outcome.states < SUSPENDED).all()


def test_device_that_fails_the_proof_is_suspended():
    outcome = run(Policy("cusum", "graduated", limit=4, challenge_s=2), column([4]), bad=True, pass_compromised=0.0)
    assert outcome.states[3, 0] == SUSPENDED


def test_passing_the_proof_does_not_protect_a_device_that_keeps_lying():
    policy = Policy("cusum", "graduated", limit=4, challenge_s=2, suspend_s=10, suspensions_allowed=2)
    outcome = run(policy, np.full((200, 1), 4.0), bad=True, pass_compromised=1.0)
    assert outcome.challenges.tolist() == [1]
    assert outcome.states[-1, 0] == REVOKED


def test_devices_are_independent():
    evidence = np.random.default_rng(0).normal(-0.2, 1.0, (500, 8))
    policy = Policy("cusum", "temporary", limit=3)
    together = run(policy, evidence).states
    alone = np.column_stack([run(policy, evidence[:, [i]]).states[:, 0] for i in range(8)])
    assert (together == alone).all()


def test_measure_separates_honest_cost_from_containment():
    evidence = np.zeros((100, 2))
    evidence[10:, 0] = 1
    compromised = np.zeros((100, 2), dtype=bool)
    compromised[10:, 0] = True
    outcome = simulate(Policy("count", "permanent", limit=1, window=1), evidence, compromised)
    result = measure(outcome, compromised, compromised)
    assert result["honest_service_loss"] == 0.0
    assert result["median_delay_s"] == 1.0
    assert result["contained_60s"] == 1.0
    assert result["exposure"] == pytest.approx(1 / 90)


def test_no_response_never_changes_state():
    outcome = run(Policy(response="none"), np.full((50, 1), 9.0), bad=True)
    assert (outcome.states == TRUSTED).all()
    assert weights(outcome.states).min() == 1.0


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        Policy(trigger="magic")
    with pytest.raises(ValueError):
        Policy(limit=0)


def test_normal_messages_do_not_erase_the_evidence_of_another_check():
    policy = Policy("cusum", "permanent", limit=5)
    calm = np.full((100, 1), -3.0)
    rare = np.zeros((100, 1))
    rare[::10] = 2.0
    assert run(policy, calm + rare).states[-1, 0] == TRUSTED
    both = simulate(policy, np.stack([calm, rare], axis=1), np.zeros((100, 1), dtype=bool))
    assert both.states[21, 0] == REVOKED > both.states[20, 0]


def test_slow_forgiveness_stops_a_device_that_lies_now_and_then():
    evidence = np.tile(np.array([2.0] * 3 + [-1.0] * 17), 10)[:, None]
    fast = Policy("cusum", "permanent", limit=10)
    slow = Policy("cusum", "permanent", limit=10, forgiveness=0.1)
    assert run(fast, evidence).states[-1, 0] == TRUSTED
    assert run(slow, evidence).states[-1, 0] == REVOKED
