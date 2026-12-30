import numpy as np
import pytest
import torch as th
from gymnasium import spaces

from stable_baselines3.common.rainbow_lite_buffers import (
    NStepPrioritizedCombinedReplayBuffer,
    NStepPrioritizedDERReplayBuffer,
    NStepPrioritizedEREReplayBuffer,
    NStepShortLongTermPrioritizedCombinedReplayBuffer,
    NStepShortLongTermPrioritizedDERReplayBuffer,
)
from stable_baselines3.dqn.ddqn_n_step_per_dueling import DDQNNStepPERDueling
from stable_baselines3.dqn.ddqnsl_n_step_per_dueling import DDQNSLNStepPERDueling
from stable_baselines3.dqn.rainbow_lite_replay import (
    RainbowLiteCER,
    RainbowLiteDER,
    RainbowLiteERE,
    RainbowLiteSLCER,
    RainbowLiteSLDER,
    RainbowLiteSLERE,
)

SINGLE = [RainbowLiteCER, RainbowLiteDER, RainbowLiteERE]
SHORT_LONG = [RainbowLiteSLCER, RainbowLiteSLDER, RainbowLiteSLERE]
OBS, ACT = spaces.Box(-np.inf, np.inf, (1,), np.float32), spaces.Discrete(2)
GAMMA = 0.9


def fill(buffer, n_steps, n_envs=1, episode=7):
    """Observation t (+ 1000 * env), reward t, episodes of `episode` steps."""
    for t in range(n_steps):
        obs = t + 1000.0 * np.arange(n_envs)
        buffer.add(
            obs[:, None],
            obs[:, None] + 1,
            np.full((n_envs, 1), t % 2),
            np.full(n_envs, float(t)),
            np.full(n_envs, float(t % episode == episode - 1)),
            th.full((n_envs, 2), float(t)),
            [{} for _ in range(n_envs)],
        )


def check_n_step(samples, last, episode=7, n_steps=3):
    """The samples are the right n-step transitions; `last`: newest transition known when they were built."""
    for i, t in enumerate(samples.observations.flatten().numpy() % 1000):
        k = min(n_steps, episode - int(t) % episode, last(t) - int(t) + 1)
        assert samples.rewards[i].item() == pytest.approx(sum(GAMMA**j * (t + j) for j in range(k)), rel=1e-5)
        assert samples.next_observations[i].item() % 1000 == t + k
        assert samples.discounts[i].item() == pytest.approx(GAMMA**k)
        assert samples.dones[i].item() == float((t + k) % episode == 0)
        assert samples.old_values[i, 0].item() == t


@pytest.mark.parametrize("n_envs", [1, 2])
@pytest.mark.parametrize("n_added", [20, 77])
def test_cer_latest(n_envs, n_added):
    buffer = NStepPrioritizedCombinedReplayBuffer(50 * n_envs, OBS, ACT, "cpu", n_envs, is_dqn=True, n_latest=4, gamma=GAMMA)
    fill(buffer, n_added, n_envs)
    tree = buffer.sum_tree.sum_tree.copy()
    expected = {t + 1000 * e for t in range(n_added - 4, n_added) for e in range(n_envs)}
    for _ in range(50):
        latest, others = buffer.sample_combined(32)
        assert set(latest.observations.flatten().tolist()) == expected and len(latest.indices) == 4 * n_envs
        assert len(others.indices) == 32 - 4 * n_envs
        assert not expected & set(others.observations.flatten().tolist())
        check_n_step(latest, lambda t: n_added - 1)
        check_n_step(others, lambda t: n_added - 1)
    np.testing.assert_array_equal(tree, buffer.sum_tree.sum_tree)


@pytest.mark.parametrize("prioritized", [True, False])
def test_cer_short_long(prioritized):
    buffer = NStepShortLongTermPrioritizedCombinedReplayBuffer(
        20, OBS, ACT, "cpu", is_dqn=True, n_latest=4, gamma=GAMMA, long_term_buffer_size=100, prioritize_short_term=prioritized
    )
    fill(buffer, 90)
    seen = set()
    for _ in range(100):
        latest, short, long = buffer.sample_short_and_long_combined(32)
        assert [len(p.indices) for p in (latest, short, long)] == [4, 12, 16]
        assert latest.observations.flatten().tolist() == [89, 88, 87, 86]
        seen |= set(short.observations.flatten().tolist())
        assert long.observations.max() < 70
    assert seen == set(range(70, 86))


@pytest.mark.parametrize("n_envs,n_added", [(1, 30), (1, 85), (2, 85), (1, 100)])
@pytest.mark.parametrize("c_k", [10, 37, 10_000])
def test_ere_recent_distribution(n_envs, n_added, c_k):
    buffer = NStepPrioritizedEREReplayBuffer(50 * n_envs, OBS, ACT, "cpu", n_envs, is_dqn=True, gamma=GAMMA)
    fill(buffer, n_added, n_envs)
    n = buffer.size() * n_envs
    np.random.seed(0)
    priorities = np.random.uniform(0.1, 3, n)
    buffer.update_priorities(np.arange(n), priorities)
    # Expected: P(i) = p_i / sum over the most recent rows
    rows = (buffer.pos - 1 - np.arange(min(int(np.ceil(c_k / n_envs)), buffer.size()))) % 50
    window = (rows[:, None] * n_envs + np.arange(n_envs)).flatten()
    expected = np.zeros(n)
    expected[window] = priorities[window] / priorities[window].sum()
    counts, draws = np.zeros(n), 1500
    for _ in range(draws):
        samples = buffer.sample_recent(32, c_k)
        np.add.at(counts, samples.indices, 1)
        np.testing.assert_allclose(samples.sampling_probabilities.flatten(), expected[samples.indices], rtol=1e-4)
    assert counts[expected == 0].sum() == 0
    np.testing.assert_allclose(counts / (32 * draws), expected, atol=0.006)


def test_der_h2_holds_n_step_transitions():
    buffer = NStepPrioritizedDERReplayBuffer(200, OBS, ACT, "cpu", is_dqn=True, gamma=GAMMA, der_lambda=0.25)
    long = NStepShortLongTermPrioritizedDERReplayBuffer(
        20, OBS, ACT, "cpu", is_dqn=True, gamma=GAMMA, der_lambda=0.25, long_term_buffer_size=200
    )
    assert buffer.buffer_size + buffer.secondary.buffer_size == 200
    for buf, der in ((buffer, buffer), (long, long.long_term_buffer)):
        fill(buf, 120)
        assert der.sample_der(32)[1] is None  # H2 is still empty
        for _ in range(4):  # also wraps around H2 (41 transitions)
            h1, _ = der.sample_der(32)
            der.store_used(h1.indices, np.linspace(0, 2, len(h1.indices)))
        assert der.secondary.full
        h1, h2 = der.sample_der(32)
        assert len(h1.indices) == 24 and len(h2.indices) == 8
        check_n_step(h1, lambda t: 119)
        check_n_step(h2, lambda t: 119)


def make(cls, seed=3, **kwargs):
    kwargs = {"learning_starts": 50, "buffer_size": 200, "policy_kwargs": {"net_arch": [16]}, **kwargs}
    if issubclass(cls, DDQNSLNStepPERDueling):
        kwargs = {"long_term_buffer_size": 400, **kwargs}
    return cls("MlpPolicy", "CartPole-v1", seed=seed, target_update_interval=100, device="cpu", **kwargs)


@pytest.mark.parametrize("tf_lambda", [0.0, 1.0])
@pytest.mark.parametrize("method", ["DER", "ERE"])
@pytest.mark.parametrize("short_long", [None, True, False])  # None: single buffer, else prioritize_short_term
def test_same_as_rainbow_lite_without_the_method(monkeypatch, tf_lambda, method, short_long):
    base = DDQNNStepPERDueling if short_long is None else DDQNSLNStepPERDueling
    cls = {("DER", True): RainbowLiteDER, ("ERE", True): RainbowLiteERE, ("DER", False): RainbowLiteSLDER,
           ("ERE", False): RainbowLiteSLERE}[method, short_long is None]  # fmt: skip
    kwargs = {"tf_lambda": tf_lambda} if short_long is None else {"tf_lambda": tf_lambda, "prioritize_short_term": short_long}
    extra = {}
    if method == "DER":
        # No sample from H2, and H1 of the size of the Rainbow Lite buffer
        size = "buffer_size" if short_long is None else "long_term_buffer_size"
        extra = {"der_lambda": 0.0, "der_h2_fraction": 0.5, size: 400 if short_long is None else 800}
    else:
        monkeypatch.setattr(cls, "_ere_phase_size", lambda self: 0)
    expected, model = make(base, **kwargs).learn(700), make(cls, **kwargs, **extra).learn(700)
    assert model._n_updates == expected._n_updates > 100
    for a, b in zip(expected.policy.parameters(), model.policy.parameters()):
        th.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("cls", SINGLE + SHORT_LONG)
@pytest.mark.parametrize("prioritize_short_term", [True, False])
def test_train_save_load(tmp_path, cls, prioritize_short_term):
    if cls in SINGLE and not prioritize_short_term:
        pytest.skip("short term buffer only")
    kwargs = {"prioritize_short_term": prioritize_short_term} if cls in SHORT_LONG else {}
    model = make(cls, tf_lambda=1.0, **kwargs)
    before = [p.clone() for p in model.policy.q_net.parameters()]
    model.learn(600)
    assert all(th.isfinite(p).all() for p in model.policy.parameters())
    assert any(not th.equal(a, b) for a, b in zip(before, model.policy.q_net.parameters()))
    model.save(tmp_path / "model")
    loaded = cls.load(tmp_path / "model", env=model.get_env())
    obs = model.observation_space.sample()
    assert model.predict(obs, deterministic=True)[0] == loaded.predict(obs, deterministic=True)[0]
    loaded.learn(200)


def test_ere_number_of_updates():
    paper = make(RainbowLiteERE, ere_continuous_updates=False).learn(1000)
    both = make(RainbowLiteERE).learn(1000)
    assert abs(paper._n_updates - 950 / 4) < 25
    assert abs(both._n_updates - 2 * 950 / 4) < 25
