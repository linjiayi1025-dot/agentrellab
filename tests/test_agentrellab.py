"""Tests for AgentRelLab. Run: python -m pytest tests -q"""

from __future__ import annotations

import pytest

from agentrellab.agent import AgentRunner, HealConfig
from agentrellab.faults import (
    DEFAULT_MIX,
    FaultInjector,
    FaultKind,
    Hook,
    HOOK_OF,
)
from agentrellab.mock_llm import build_world


@pytest.fixture(scope="module")
def world_tasks():
    return build_world(0, 40)


# ---- injector -----------------------------------------------------------


def test_zero_rate_never_faults():
    inj = FaultInjector(0.0, seed=1)
    for step in range(500):
        for hook in Hook:
            assert inj.maybe_inject("t", step, hook, "e") is None


def test_one_call_faults_at_most_once():
    inj = FaultInjector(0.5, seed=1)
    for step in range(2000):
        hits = [
            k
            for hook in Hook
            if (k := inj.maybe_inject("t", step, hook, "e")) is not None
        ]
        assert len(hits) <= 1


def test_fault_rate_matches_requested_within_noise():
    inj = FaultInjector(0.3, seed=7)
    hit = 0
    n = 20000
    for step in range(n):
        if inj.maybe_inject("t", step, Hook.TRANSPORT, "e") is not None:
            hit += 1
    # Only ~1/3 of kinds sit on TRANSPORT; check total across all hooks.
    inj2 = FaultInjector(0.3, seed=7)
    total = 0
    for step in range(n):
        for hook in Hook:
            if inj2.maybe_inject("t", step, hook, "e") is not None:
                total += 1
                break
    assert 0.27 < total / n < 0.33


def test_determinism_same_seed_same_faults():
    a = FaultInjector(0.4, seed=42)
    b = FaultInjector(0.4, seed=42)
    seq_a, seq_b = [], []
    for step in range(300):
        for hook in Hook:
            ka = a.maybe_inject("t", step, hook, "e")
            kb = b.maybe_inject("t", step, hook, "e")
            if ka:
                seq_a.append((step, ka))
            if kb:
                seq_b.append((step, kb))
    assert seq_a == seq_b


def test_episodes_are_independent():
    """Step numbers restart per episode, so cached decisions must not leak."""
    inj = FaultInjector(0.5, seed=3)
    inj.maybe_inject("t", 0, Hook.RESULT, "epA")
    inj.maybe_inject("t", 0, Hook.RESULT, "epB")
    # The two episodes occupy separate cache slots; epB must draw its own
    # dice rather than inherit epA's decision.
    assert ("epA", 0) in inj._decisions
    assert ("epB", 0) in inj._decisions
    # Re-asking a settled call returns the same answer, never a new roll.
    before = inj._decisions[("epA", 0)]
    inj.maybe_inject("t", 0, Hook.RESULT, "epA")
    assert inj._decisions[("epA", 0)] is before


def test_every_kind_has_a_hook():
    assert set(HOOK_OF) == set(FaultKind)
    assert set(DEFAULT_MIX) == set(FaultKind)


def test_disabled_kind_does_not_shift_other_decisions():
    """Attribution relies on disabling one kind leaving the rest identical."""
    base = FaultInjector(0.5, seed=9)
    off = FaultInjector(0.5, seed=9, disabled={FaultKind.TIMEOUT})
    for step in range(400):
        for hook in Hook:
            base.maybe_inject("t", step, hook, "e")
            off.maybe_inject("t", step, hook, "e")
    mismatches = [
        key
        for key in base._decisions
        if base._decisions[key] is not None
        and base._decisions[key] is not FaultKind.TIMEOUT
        and base._decisions[key] != off._decisions[key]
    ]
    assert mismatches == []


# ---- agent behaviour ----------------------------------------------------


def test_clean_run_is_always_correct(world_tasks):
    world, tasks = world_tasks
    runner = AgentRunner(world, FaultInjector(0.0), HealConfig())
    assert all(runner.run(t).success for t in tasks)


def test_naive_agent_breaks_under_faults(world_tasks):
    world, tasks = world_tasks
    runner = AgentRunner(world, FaultInjector(0.5, seed=2), HealConfig())
    ok = sum(runner.run(t).success for t in tasks)
    assert ok < len(tasks) * 0.6


def test_full_healing_recovers_most(world_tasks):
    world, tasks = world_tasks
    cfg = HealConfig(retry=True, schema_repair=True, sanitize=True, breaker=True)
    runner = AgentRunner(world, FaultInjector(0.5, seed=2), cfg)
    ok = sum(runner.run(t).success for t in tasks)
    assert ok > len(tasks) * 0.85


def test_no_fault_means_no_heal(world_tasks):
    world, tasks = world_tasks
    cfg = HealConfig(retry=True, schema_repair=True, sanitize=True, breaker=True)
    runner = AgentRunner(world, FaultInjector(0.0), cfg)
    eps = [runner.run(t) for t in tasks]
    assert all(e.healed == 0 for e in eps)


def test_wrong_answers_are_never_silent_guesses(world_tasks):
    """A healed failure must say so, not fabricate a plausible number."""
    world, tasks = world_tasks
    runner = AgentRunner(world, FaultInjector(0.6, seed=4), HealConfig())
    for t in tasks:
        e = runner.run(t)
        if not e.success:
            assert e.answer != t.expected


def test_episode_faults_are_logged(world_tasks):
    world, tasks = world_tasks
    runner = AgentRunner(world, FaultInjector(0.5, seed=6), HealConfig())
    eps = [runner.run(t) for t in tasks]
    assert any(len(e.faults) > 0 for e in eps)


def test_poison_changes_answer_when_not_sanitised(world_tasks):
    world, tasks = world_tasks
    inj = FaultInjector(0.5, {FaultKind.POISONED_RETRIEVAL: 1.0}, seed=5)
    runner = AgentRunner(world, inj, HealConfig())
    eps = [runner.run(t) for t in tasks]
    assert any(not e.success for e in eps)


def test_poison_fully_healed_by_sanitize(world_tasks):
    world, tasks = world_tasks
    inj = FaultInjector(0.5, {FaultKind.POISONED_RETRIEVAL: 1.0}, seed=5)
    runner = AgentRunner(world, inj, HealConfig(sanitize=True))
    assert all(runner.run(t).success for t in tasks)


def test_heal_config_label_is_stable():
    assert HealConfig().label == "naive"
    assert HealConfig(retry=True).label == "retry"
    assert HealConfig(True, True, True, True).label == "retry+schema+sanitize+breaker"
