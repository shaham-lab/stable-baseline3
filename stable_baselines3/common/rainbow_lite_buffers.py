"""
Replay buffers of the Rainbow Lite + CER / DER / ERE agents (``dqn/rainbow_lite_replay.py``).

Rainbow Lite = Double DQN + n-step returns + PER + dueling (``DDQNNStepPERDueling`` and its short / long term version).
Every buffer keeps the n-step returns and the prioritized sampling of Rainbow Lite and adds one replay method to them.
"""

from typing import Any, ClassVar, Optional

import numpy as np

from stable_baselines3.common.buffers import (
    DER_H2_FRACTION,
    DERSecondaryReplayBuffer,
    EREReplayBuffer,
    NStepLongTermPrioritizedReplayBuffer,
    NStepPrioritizedReplayBuffer,
    NStepShortLongTermPrioritizedReplayBuffer,
    PrioritizedReplayBuffer,
)
from stable_baselines3.common.type_aliases import PrioritizedReplayBufferSamples
from stable_baselines3.common.vec_env import VecNormalize

Samples = Optional[PrioritizedReplayBufferSamples]


def short_long_batch_sizes(buffer: Any, batch_size: int, min_short: int = 0) -> tuple[int, int]:
    """
    (short, long) term batch sizes, same rule as ``ShortLongTermReplayBuffer.sample_short_and_long()``: everything from
    the short term buffer while the long term one has too few samples. The short term part has at least ``min_short``.
    """
    short = max(round(batch_size * buffer.sampling_fraction), min_short)
    long = batch_size - short
    if not (buffer.long_term_buffer.pos >= long or buffer.long_term_buffer.full):
        return batch_size, 0
    return short, long


# ----------------------------------------------------------------------------------------------------------
# CER: combined experience replay (Zhang & Sutton, 2017)
# ----------------------------------------------------------------------------------------------------------
class _CombinedMixin:
    """
    Every batch holds the latest ``n_latest`` transitions of every env, the rest is sampled as usual (PER, or uniformly
    from a uniform short term buffer) from the older transitions, so that the latest ones are not sampled twice.

    The n-step returns of the latest ``n_steps - 1`` transitions are cut at the newest one (they bootstrap from its next
    observation with gamma^k, k < n_steps), as for every sample of the ``NStepPrioritizedReplayBuffer``.
    """

    def __init__(self, *args, n_latest: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        assert 1 <= n_latest <= self.buffer_size, f"n_latest must be in [1, buffer size per env], got {n_latest}"
        self.n_latest = n_latest
        self.description_suffix = f", CER: latest {n_latest} transition(s) per env in every batch"

    def _latest_indices(self) -> np.ndarray:
        """Flat indices of the latest transitions (only the ones already collected), newest first."""
        rows = (self.pos - 1 - np.arange(min(self.n_latest, self.size()))) % self.buffer_size
        return (rows[:, None] * self.n_envs + np.arange(self.n_envs)).flatten()

    def sample_combined(self, batch_size: int, env: Optional[VecNormalize] = None) -> tuple[Samples, Samples]:
        """
        :return: (latest transitions, the other samples), the latter is ``None`` if the latest ones fill the batch.
            The latest transitions are always in the batch: their sampling probability is 1.
        """
        latest = self._latest_indices()
        n_others = batch_size - len(latest)
        assert n_others >= 0, f"The batch size ({batch_size}) must be at least the number of latest transitions ({len(latest)})"
        latest_samples = self._get_prioritized_samples(latest, np.ones(len(latest), dtype=np.float32), env)
        return latest_samples, self._sample_older(n_others, latest, env) if n_others > 0 else None

    def _sample_older(self, batch_size: int, latest: np.ndarray, env: Optional[VecNormalize]) -> PrioritizedReplayBufferSamples:
        n_older_rows = self.size() - self.n_latest
        if n_older_rows <= 0:
            # The buffer holds nothing else yet
            return self.sample(batch_size, env)
        if not getattr(self, "prioritize_short_term", True):
            # Uniform short term buffer: older rows, from the oldest one
            rows = ((self.pos if self.full else 0) + np.random.randint(0, n_older_rows, size=batch_size)) % self.buffer_size
            flat_indices = rows * self.n_envs + np.random.randint(0, self.n_envs, size=batch_size)
            probabilities = np.full(batch_size, 1.0 / (n_older_rows * self.n_envs), dtype=np.float32)
            return self._get_prioritized_samples(flat_indices, probabilities, env)
        # PER: hide the latest transitions from the sum tree while sampling
        priorities = self.sum_tree.get(latest)
        self.sum_tree.set(latest, np.zeros(len(latest)))
        try:
            return self.sample(batch_size, env)
        finally:
            self.sum_tree.set(latest, priorities)


class NStepPrioritizedCombinedReplayBuffer(_CombinedMixin, NStepPrioritizedReplayBuffer):
    """n-step PER buffer + CER, see ``_CombinedMixin``."""


class NStepShortLongTermPrioritizedCombinedReplayBuffer(_CombinedMixin, NStepShortLongTermPrioritizedReplayBuffer):
    """
    n-step PER short + long term buffers + CER: the latest transitions are always in the short term buffer, so they are
    part of the short term samples (at least ``n_latest * n_envs`` of them).
    """

    def sample_short_and_long_combined(
        self, batch_size: int, env: Optional[VecNormalize] = None
    ) -> tuple[Samples, Samples, Samples]:
        """:return: (latest transitions, other short term samples, long term samples)"""
        n_short, n_long = short_long_batch_sizes(self, batch_size, min_short=self.n_latest * self.n_envs)
        latest, short = self.sample_combined(n_short, env)
        return latest, short, self.long_term_buffer.sample(n_long, env) if n_long > 0 else None


# ----------------------------------------------------------------------------------------------------------
# Short + long term buffers with another long term buffer class
# ----------------------------------------------------------------------------------------------------------
class _NStepShortCustomLongReplayBuffer(NStepShortLongTermPrioritizedReplayBuffer):
    """
    ``NStepShortLongTermPrioritizedReplayBuffer`` with a long term buffer of class ``long_term_buffer_cls``,
    ``long_term_kwargs`` are its additional arguments.
    """

    long_term_buffer_cls: ClassVar[type[NStepLongTermPrioritizedReplayBuffer]]

    def __init__(
        self,
        short_term_buffer_size: int,
        observation_space,
        action_space,
        device="auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        is_dqn: bool = False,
        long_term_buffer_size: int = 1_000_000,
        sampling_fraction: float = 0.5,
        priority_exponent: float = 1.0,
        n_steps: int = 3,
        gamma: float = 0.99,
        prioritize_short_term: bool = True,
        **long_term_kwargs,
    ):
        shared: dict[str, Any] = dict(
            device=device,
            n_envs=n_envs,
            optimize_memory_usage=optimize_memory_usage,
            handle_timeout_termination=handle_timeout_termination,
            is_dqn=is_dqn,
            priority_exponent=priority_exponent,
        )
        # The parent __init__ is skipped: it would also allocate its own long term buffer
        NStepPrioritizedReplayBuffer.__init__(
            self, short_term_buffer_size, observation_space, action_space, n_steps=n_steps, gamma=gamma, **shared
        )
        assert self.buffer_size >= n_steps, "The short term buffer must hold at least `n_steps` transitions per env"
        self.long_term_buffer = self.long_term_buffer_cls(
            long_term_buffer_size,
            observation_space,
            action_space,
            **shared,
            **long_term_kwargs,
        )
        self.sampling_fraction = sampling_fraction
        self.prioritize_short_term = prioritize_short_term


# ----------------------------------------------------------------------------------------------------------
# DER: double experience replay (Han et al., 2021)
# ----------------------------------------------------------------------------------------------------------
class NStepDERSecondaryReplayBuffer(DERSecondaryReplayBuffer):
    """Second memory H2 of DER, holding n-step transitions: also stores their bootstrap discounts gamma^k."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.discounts = np.zeros((self.buffer_size, 1), dtype=np.float32)

    def add_transitions(self, *args, discounts: np.ndarray, **kwargs) -> None:  # type: ignore[override]
        # As the parent: only the last buffer_size transitions are kept
        discounts = np.asarray(discounts).reshape(-1, 1)[-self.buffer_size :]
        self.discounts[(self.pos + np.arange(len(discounts))) % self.buffer_size] = discounts
        super().add_transitions(*args, **kwargs)

    def sample(self, batch_size: int, env: Optional[VecNormalize] = None) -> PrioritizedReplayBufferSamples:  # type: ignore[override]
        samples = super().sample(batch_size, env)
        return samples._replace(discounts=self.to_torch(self.discounts[samples.indices]))


class _DERMixin:
    """
    Double experience replay on top of a prioritized n-step buffer, sharing the memory budget ``buffer_size``:

    - H1 (this buffer): every new transition, sampled with PER as in Rainbow Lite (uniformly in ``DERReplayBuffer``)
    - H2 (``secondary``): copies of the n-step transitions of the H1 samples used in an update, with the priorities of
      the DER paper, exp(|TD error|) decreasing with every reuse

    See ``DERReplayBuffer`` for the parameters.
    """

    def __init__(
        self,
        buffer_size: int,
        observation_space,
        action_space,
        device="auto",
        n_envs: int = 1,
        *args,
        is_dqn: bool = False,
        der_lambda: float = 0.1,
        h2_fraction: float = DER_H2_FRACTION,
        h2_learning_starts: int = 32,
        max_log_priority: float = 50.0,
        **kwargs,
    ):
        assert 0.0 <= der_lambda <= 1.0, f"der_lambda must be in [0, 1], got {der_lambda}"
        assert 0.0 < h2_fraction < 1.0, f"h2_fraction must be in (0, 1), got {h2_fraction}"
        h2_size = max(1, round(buffer_size * h2_fraction))
        assert buffer_size - h2_size >= n_envs, f"The memory budget {buffer_size} is too small for H1"
        super().__init__(
            buffer_size - h2_size, observation_space, action_space, device, n_envs, *args, is_dqn=is_dqn, **kwargs
        )
        self.secondary = NStepDERSecondaryReplayBuffer(
            h2_size, observation_space, action_space, device, is_dqn, max_log_priority
        )
        self.der_lambda = der_lambda
        self.h2_learning_starts = h2_learning_starts
        self.description_suffix = (
            f" (DER H1); DER H2: used transitions, TD-error priorities exp(|delta|) ** w, size {h2_size}, "
            f"{der_lambda} of each batch"
        )

    def reset(self) -> None:
        super().reset()
        self.secondary.reset()

    def sample_der(self, batch_size: int, env: Optional[VecNormalize] = None) -> tuple[Samples, Samples]:
        """
        ``round(der_lambda * batch_size)`` samples from H2 (once it holds ``h2_learning_starts`` transitions),
        the rest from H1 (PER).

        :return: (H1 samples, H2 samples), ``None`` when nothing is taken from a memory
        """
        n_h2 = round(batch_size * self.der_lambda) if self.secondary.size() >= self.h2_learning_starts else 0
        n_h1 = batch_size - n_h2
        return (
            self.sample(n_h1, env) if n_h1 > 0 else None,
            self.secondary.sample(n_h2, env) if n_h2 > 0 else None,
        )

    def _raw_n_step(self, rows: np.ndarray, envs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(n-step returns, next observations, dones, discounts), not normalized."""
        raise NotImplementedError

    def store_used(self, flat_indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Copy the n-step transitions of the H1 samples used in an update into H2, with priority exp(|TD error|)."""
        rows, envs = flat_indices // self.n_envs, flat_indices % self.n_envs
        returns, next_obs, dones, discounts = self._raw_n_step(rows, envs)
        old_values = self.old_values[rows, envs] if self.is_dqn else (self.old_values1[rows, envs], self.old_values2[rows, envs])
        self.secondary.add_transitions(
            self.observations[rows, envs],
            next_obs,
            self.actions[rows, envs],
            returns.flatten(),
            dones.flatten(),
            old_values,
            np.asarray(td_errors).flatten(),
            discounts=discounts,
        )


class NStepPrioritizedDERReplayBuffer(_DERMixin, NStepPrioritizedReplayBuffer):
    """n-step PER buffer + DER, ``buffer_size`` is the memory budget of H1 + H2, see ``_DERMixin``."""

    def _raw_n_step(self, rows, envs):
        return self._n_step_transitions(rows, envs)


class NStepLongTermPrioritizedDERReplayBuffer(_DERMixin, NStepLongTermPrioritizedReplayBuffer):
    """Long term buffer of ``NStepShortLongTermPrioritizedDERReplayBuffer``: its rows already are n-step transitions."""

    def _raw_n_step(self, rows, envs):
        dones = self.dones[rows, envs] * (1 - self.timeouts[rows, envs])
        return self.rewards[rows, envs], self.next_observations[rows, envs], dones, self.discounts[rows, envs]


class NStepShortLongTermPrioritizedDERReplayBuffer(_NStepShortCustomLongReplayBuffer):
    """n-step PER short term buffer + long term DER memory (H1 with PER, H2) of budget ``long_term_buffer_size``."""

    long_term_buffer_cls = NStepLongTermPrioritizedDERReplayBuffer

    def sample_short_and_long_der(
        self, batch_size: int, env: Optional[VecNormalize] = None
    ) -> tuple[Samples, Samples, Samples]:
        """:return: (short term samples, long term H1 samples, long term H2 samples)"""
        n_short, n_long = short_long_batch_sizes(self, batch_size)
        short = self.sample(n_short, env) if n_short > 0 else None
        long_h1, long_h2 = self.long_term_buffer.sample_der(n_long, env) if n_long > 0 else (None, None)
        return short, long_h1, long_h2


# ----------------------------------------------------------------------------------------------------------
# ERE: emphasizing recent experience (Wang et al., 2020)
# ----------------------------------------------------------------------------------------------------------
class _EREMixin(PrioritizedReplayBuffer):
    """
    ERE on top of a prioritized buffer: ``sample()`` is PER over the whole buffer, ``sample_recent()`` is PER restricted
    to the ``c_k`` most recent transitions (``recent_window()``), i.e. P(i) = p_i / sum of the p_k of these transitions.

    :param c_min: Minimum number of recent transitions to sample from (5000 in the paper)
    """

    # c_k = max(N * eta^(k * 1000 / K), c_min), capped to the number of stored transitions
    recent_window = EREReplayBuffer.recent_window

    def __init__(self, *args, c_min: int = 5000, **kwargs):
        super().__init__(*args, **kwargs)
        self.c_min = c_min
        self.description_suffix = f", emphasizing recent experience (ERE, c_min {c_min})"

    def _mass_before(self, leaf: int) -> float:
        """Sum of the priorities of the leaves before ``leaf``."""
        tree, node, mass = self.sum_tree.sum_tree, leaf + self.sum_tree.capacity, 0.0
        if leaf >= self.sum_tree.capacity:
            return self.sum_tree.root
        while node > 1:
            if node % 2 == 1:
                mass += tree[node - 1]
            node //= 2
        return float(mass)

    def sample_recent(self, batch_size: int, c_k: int, env: Optional[VecNormalize] = None) -> PrioritizedReplayBufferSamples:
        """
        Stratified prioritized sampling among the ``c_k`` most recent transitions
        (the ``ceil(c_k / n_envs)`` most recent rows, every env of each row).
        """
        n_rows = min(max(1, -(-c_k // self.n_envs)), self.size())
        start = (self.pos - n_rows) % self.buffer_size
        end = start + n_rows
        # Recent rows, oldest first: one range of leaves, or two when they wrap around the end of the buffer
        ranges = [(start, min(end, self.buffer_size))] + ([(0, end - self.buffer_size)] if end > self.buffer_size else [])
        lows, highs = (np.array(bounds) * self.n_envs for bounds in zip(*ranges))
        before = np.array([self._mass_before(low) for low in lows])
        masses = np.array([self._mass_before(high) for high in highs]) - before
        total = masses.sum()

        bounds = np.linspace(0.0, 1.0, batch_size + 1)
        targets = np.random.uniform(bounds[:-1], bounds[1:]) * total
        which = (targets >= masses[0]).astype(int) if len(ranges) == 2 else np.zeros(batch_size, dtype=int)
        targets = targets - which * masses[0] + before[which]
        # The clip only matters for float rounding at the ends of the ranges
        flat_indices = np.clip(self.sum_tree.query(targets), lows[which], highs[which] - 1)
        probabilities = (self.sum_tree.get(flat_indices) / total).astype(np.float32)
        return self._get_prioritized_samples(flat_indices, probabilities, env)


class NStepPrioritizedEREReplayBuffer(_EREMixin, NStepPrioritizedReplayBuffer):
    """n-step PER buffer + ERE, see ``_EREMixin``."""


class NStepLongTermPrioritizedEREReplayBuffer(_EREMixin, NStepLongTermPrioritizedReplayBuffer):
    """Long term buffer of ``NStepShortLongTermPrioritizedEREReplayBuffer``."""


class NStepShortLongTermPrioritizedEREReplayBuffer(_NStepShortCustomLongReplayBuffer):
    """n-step PER short term buffer + n-step PER long term buffer with ERE (on the long term buffer only)."""

    long_term_buffer_cls = NStepLongTermPrioritizedEREReplayBuffer

    def sample_short_and_long_recent(
        self, batch_size: int, c_k: int, env: Optional[VecNormalize] = None
    ) -> tuple[Samples, Samples]:
        """:return: (short term samples, samples of the ``c_k`` most recent long term transitions)"""
        n_short, n_long = short_long_batch_sizes(self, batch_size)
        return (
            self.sample(n_short, env) if n_short > 0 else None,
            self.long_term_buffer.sample_recent(n_long, c_k, env) if n_long > 0 else None,
        )
