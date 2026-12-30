"""
Rainbow Lite with another replay method: CER, DER or ERE.

Rainbow Lite = Double DQN + n-step returns + PER + dueling, on the DQN with target network, without the distributional
loss and the noisy nets: ``DDQNNStepPERDueling`` (single buffer) and ``DDQNSLNStepPERDueling`` (short + long term buffers).

    replay method   single buffer     short + long term buffers
    CER             RainbowLiteCER    RainbowLiteSLCER   (latest transitions in the short term part)
    DER             RainbowLiteDER    RainbowLiteSLDER   (long term buffer = DER memory)
    ERE             RainbowLiteERE    RainbowLiteSLERE   (ERE on the long term buffer)

All the components of Rainbow Lite are kept, PER included. A batch is made of parts (e.g. latest / short / long):

    loss = 1/B sum_parts sum_{j in part} w_j [ (Q_j - y_j)^2 + tf_lambda * (Q_j - Q_old_j)^2 ]

with y_j the n-step Double DQN target. w_j is the PER importance-sampling weight normalized over the part for the samples
drawn by PER, and 1 for the others (latest transitions, H2 samples, uniform short term samples). The SUFT term
(tf_lambda) is on every sample with a single buffer, on the short term samples only with the short + long term buffers.
"""

from typing import Any, ClassVar, NamedTuple, Optional, Union

import numpy as np
import torch as th

from stable_baselines3.common.buffers import DER_H2_FRACTION, CombinedReplayBuffer, PrioritizedReplayBuffer, ReplayBuffer
from stable_baselines3.common.rainbow_lite_buffers import (
    NStepPrioritizedCombinedReplayBuffer,
    NStepPrioritizedDERReplayBuffer,
    NStepPrioritizedEREReplayBuffer,
    NStepShortLongTermPrioritizedCombinedReplayBuffer,
    NStepShortLongTermPrioritizedDERReplayBuffer,
    NStepShortLongTermPrioritizedEREReplayBuffer,
)
from stable_baselines3.common.type_aliases import GymEnv, PrioritizedReplayBufferSamples
from stable_baselines3.dqn.ddqn_n_step_per_dueling import DDQNNStepPERDueling
from stable_baselines3.dqn.ddqnsl_n_step_per_dueling import DDQNSLNStepPERDueling
from stable_baselines3.dqn.dqn_der import DQNDER
from stable_baselines3.dqn.dqn_ere import DQNERE
from stable_baselines3.dqn.dueling_policies import DuelingDQNPolicy


class BatchPart(NamedTuple):
    """Samples of a batch that share the same treatment."""

    name: str
    data: Optional[PrioritizedReplayBufferSamples]  # None: nothing sampled
    per_buffer: Optional[PrioritizedReplayBuffer] = None  # buffer whose PER priorities are updated (None: no update)
    per_weights: bool = False  # importance-sampling weights (samples drawn by PER), otherwise 1
    suft: bool = True  # SUFT term on these samples


class _BatchPartsMixin:
    """Training step on a batch made of ``BatchPart``, for the agents built on ``DDQN(SL)NStepPERDueling``."""

    def _sample_parts(self, batch_size: int) -> list[BatchPart]:
        raise NotImplementedError

    def _after_loss(self, parts: list[BatchPart], td_errors: dict[str, th.Tensor]) -> None:
        """Called with the |TD errors| of every part, before the gradient step."""

    def _short_part(self, data: Optional[PrioritizedReplayBufferSamples]) -> BatchPart:
        """Short term samples: PER or uniform, with the SUFT term."""
        prioritized = self.replay_buffer.prioritize_short_term
        return BatchPart("short", data, self.replay_buffer if prioritized else None, per_weights=prioritized)

    def _loss(self, parts: list[BatchPart], batch_size: int) -> th.Tensor:
        loss = th.zeros((), device=self.device)
        td_errors = {}
        for part in parts:
            if part.data is None:
                continue
            td_loss, suft_term = self._per_sample_losses(part.data)
            weights = self._per_loss_weights(part.data) if part.per_weights else th.ones_like(td_loss)
            loss = loss + (weights * td_loss).sum()
            # SUFT CHANGE
            if part.suft and suft_term is not None:
                loss = loss + (weights * suft_term).sum() * self.tf_lambda
            # SUFT CHANGE until here
            if part.per_buffer is not None:
                # New PER priorities: the TD errors (not the SUFT term)
                part.per_buffer.update_priorities(part.data.indices, self._priorities(td_loss))
            td_errors[part.name] = td_loss.detach().sqrt()
            self._batch_stats.setdefault(f"batch_fraction_{part.name}", []).append(len(td_loss) / batch_size)
            if part.per_weights:
                self._batch_stats.setdefault(f"per_mean_weight_{part.name}", []).append(weights.mean().item())
        self._after_loss(parts, td_errors)
        return loss / batch_size

    # Backward pass, gradient clipping and optimizer step on self._loss(parts, batch_size)
    _gradient_step = DQNERE._gradient_step

    def _log_batch_stats(self) -> None:
        for name, values in self._batch_stats.items():
            self.logger.record(f"train/{name}", np.mean(values))

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update learning rate according to schedule
        self._update_learning_rate(self.policy.optimizer)

        self._batch_stats: dict[str, list[float]] = {}
        losses = [self._gradient_step(self._sample_parts(batch_size), batch_size) for _ in range(gradient_steps)]

        # Increase update counter
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
        self._log_batch_stats()

    def learn(self, *args, tb_log_name: Optional[str] = None, **kwargs):
        return super().learn(*args, tb_log_name=tb_log_name or type(self).__name__, **kwargs)


# ----------------------------------------------------------------------------------------------------------
# CER
# ----------------------------------------------------------------------------------------------------------
class RainbowLiteCER(_BatchPartsMixin, DDQNNStepPERDueling):
    """
    Rainbow Lite + combined experience replay (CER, Zhang & Sutton, 2017, https://arxiv.org/abs/1712.01275), see ``DQNCER``.

    Every batch holds the latest ``cer_n_latest`` transitions, the rest is drawn by PER from the older transitions.
    The latest transitions are always in the batch, so they have no importance-sampling correction (weight 1);
    their priorities are updated as the ones of the other samples.

    :param cer_n_latest: Number of latest transitions (per env) in every batch, default ``train_freq``: all the
        transitions collected since the previous update (1: original CER)
    See ``DDQNNStepPERDueling`` for the other parameters.
    """

    replay_buffer_cls: ClassVar[type[ReplayBuffer]] = NStepPrioritizedCombinedReplayBuffer

    def __init__(
        self,
        policy: Union[str, type[DuelingDQNPolicy]],
        env: Union[GymEnv, str],
        *,
        cer_n_latest: Optional[int] = None,
        train_freq: Union[int, tuple[int, str]] = 4,
        replay_buffer_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        if cer_n_latest is None:
            cer_n_latest = CombinedReplayBuffer.n_latest_from_train_freq(train_freq)
        replay_buffer_kwargs = {**(replay_buffer_kwargs or {}), "n_latest": cer_n_latest}
        super().__init__(policy, env, train_freq=train_freq, replay_buffer_kwargs=replay_buffer_kwargs, **kwargs)

    def _sample_parts(self, batch_size: int) -> list[BatchPart]:
        latest, others = self.replay_buffer.sample_combined(batch_size, env=self._vec_normalize_env)
        return [
            BatchPart("latest", latest, self.replay_buffer),
            BatchPart("per", others, self.replay_buffer, per_weights=True),
        ]


class RainbowLiteSLCER(RainbowLiteCER, DDQNSLNStepPERDueling):
    """
    Short / long term version of ``RainbowLiteCER``: the latest transitions are part of the short term samples (at least
    ``cer_n_latest * n_envs`` of them), the long term part is drawn by PER as in ``DDQNSLNStepPERDueling``.

    See ``RainbowLiteCER`` and ``DDQNSLNStepPERDueling`` for the parameters.
    """

    replay_buffer_cls: ClassVar[type[ReplayBuffer]] = NStepShortLongTermPrioritizedCombinedReplayBuffer

    def _sample_parts(self, batch_size: int) -> list[BatchPart]:
        buffer = self.replay_buffer
        latest, short, long = buffer.sample_short_and_long_combined(batch_size, env=self._vec_normalize_env)
        return [
            BatchPart("latest", latest, buffer if buffer.prioritize_short_term else None),
            self._short_part(short),
            BatchPart("long", long, buffer.long_term_buffer, per_weights=True, suft=False),
        ]


# ----------------------------------------------------------------------------------------------------------
# DER
# ----------------------------------------------------------------------------------------------------------
class RainbowLiteDER(_BatchPartsMixin, DDQNNStepPERDueling):
    """
    Rainbow Lite + double experience replay (DER, Han et al., 2021, https://doi.org/10.1155/2021/6652042), see ``DQNDER``.

    - H1: every new transition, drawn by PER as in Rainbow Lite (``DQNDER`` samples it uniformly)
    - H2: copies of the n-step transitions of the H1 samples used in an update, with the priorities of the DER paper:
      p = exp(|delta|) at insertion, p <- p ** w at every reuse, w = delta^2 / sum_batch delta^2.
      No importance-sampling weights, as in the DER paper

    :param der_lambda: Fraction of each batch taken from H2 (0: Rainbow Lite with a buffer of the size of H1)
    :param der_h2_fraction: Fraction of the memory budget ``buffer_size`` given to H2
    See ``DDQNNStepPERDueling`` for the other parameters (``buffer_size`` is the memory budget of H1 + H2).
    """

    replay_buffer_cls: ClassVar[type[ReplayBuffer]] = NStepPrioritizedDERReplayBuffer

    def __init__(
        self,
        policy: Union[str, type[DuelingDQNPolicy]],
        env: Union[GymEnv, str],
        *,
        der_lambda: float = 0.1,
        der_h2_fraction: float = DER_H2_FRACTION,
        batch_size: int = 32,
        replay_buffer_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        replay_buffer_kwargs = {
            "der_lambda": der_lambda,
            "h2_fraction": der_h2_fraction,
            # H2 is sampled once it holds a full batch
            "h2_learning_starts": batch_size,
            **(replay_buffer_kwargs or {}),
        }
        super().__init__(policy, env, batch_size=batch_size, replay_buffer_kwargs=replay_buffer_kwargs, **kwargs)

    def _der_buffer(self) -> Any:
        return self.replay_buffer

    def _sample_parts(self, batch_size: int) -> list[BatchPart]:
        h1, h2 = self.replay_buffer.sample_der(batch_size, env=self._vec_normalize_env)
        return [BatchPart("h1", h1, self.replay_buffer, per_weights=True), BatchPart("h2", h2)]

    def _after_loss(self, parts: list[BatchPart], td_errors: dict[str, th.Tensor]) -> None:
        # Update the H2 priorities and copy the used H1 transitions into H2
        data = {part.name: part.data for part in parts}
        DQNDER._update_der(self._der_buffer(), data["h1"], td_errors.get("h1"), data["h2"], td_errors.get("h2"))


class RainbowLiteSLDER(RainbowLiteDER, DDQNSLNStepPERDueling):
    """
    Short / long term version of ``RainbowLiteDER``: the long term buffer is a DER memory of budget
    ``long_term_buffer_size`` (H1 drawn by PER + H2), ``der_lambda`` is the fraction of the long term samples from H2.

    See ``RainbowLiteDER`` and ``DDQNSLNStepPERDueling`` for the parameters.
    """

    replay_buffer_cls: ClassVar[type[ReplayBuffer]] = NStepShortLongTermPrioritizedDERReplayBuffer

    def _der_buffer(self) -> Any:
        return self.replay_buffer.long_term_buffer

    def _sample_parts(self, batch_size: int) -> list[BatchPart]:
        short, h1, h2 = self.replay_buffer.sample_short_and_long_der(batch_size, env=self._vec_normalize_env)
        return [
            self._short_part(short),
            BatchPart("h1", h1, self.replay_buffer.long_term_buffer, per_weights=True, suft=False),
            BatchPart("h2", h2, suft=False),
        ]


# ----------------------------------------------------------------------------------------------------------
# ERE
# ----------------------------------------------------------------------------------------------------------
class RainbowLiteERE(_BatchPartsMixin, DDQNNStepPERDueling):
    """
    Rainbow Lite + emphasizing recent experience (ERE, Wang et al., 2020, https://proceedings.mlr.press/v119/wang20x.html),
    with the update schedule of ``DQNERE``: a phase of K updates after every episode, the k-th one drawn by PER from the
    c_k = max(N * eta^(k * 1000 / K), c_min) most recent transitions (uniformly in ``DQNERE``).

    With ``ere_continuous_updates=True`` (default, as ``DQNERE``) the usual Rainbow Lite updates every ``train_freq``
    steps are done too, so with ``ere_updates_per_step=0.25`` the agent does twice as many updates as Rainbow Lite;
    with ``False`` (paper) it does about the same number.

    See ``DQNERE`` for the ``ere_*`` parameters and ``DDQNNStepPERDueling`` for the other ones.
    """

    replay_buffer_cls: ClassVar[type[ReplayBuffer]] = NStepPrioritizedEREReplayBuffer

    def __init__(
        self,
        policy: Union[str, type[DuelingDQNPolicy]],
        env: Union[GymEnv, str],
        *,
        ere_eta0: float = 0.995,
        ere_c_min: int = 5000,
        ere_updates_per_step: float = 0.25,
        ere_continuous_updates: bool = True,
        replay_buffer_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        assert 0.0 < ere_eta0 <= 1.0, f"ere_eta0 must be in (0, 1], got {ere_eta0}"
        self.ere_eta0 = ere_eta0
        self.ere_updates_per_step = ere_updates_per_step
        self.ere_continuous_updates = ere_continuous_updates
        # Episode count and timestep of the last ERE phase
        self._ere_last_episode = 0
        self._ere_last_timestep = 0
        replay_buffer_kwargs = {"c_min": ere_c_min, **(replay_buffer_kwargs or {})}
        super().__init__(policy, env, replay_buffer_kwargs=replay_buffer_kwargs, **kwargs)

    # Number of updates of the ERE phase to run now
    _ere_phase_size = DQNERE._ere_phase_size

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self._batch_stats = {}
        # Update schedule of DQNERE, with the sampling and the loss of this agent
        DQNERE.train(self, gradient_steps, batch_size)  # type: ignore[arg-type]
        self._log_batch_stats()

    def _ere_buffer(self) -> Any:
        """The buffer whose recent transitions are emphasized."""
        return self.replay_buffer

    def _parts(self, data: Any) -> list[BatchPart]:
        return [BatchPart("per", data, self.replay_buffer, per_weights=True)]

    def _sample_uniform(self, batch_size: int) -> list[BatchPart]:
        """Usual updates: PER over the whole buffer (named after the uniform sampling of ``DQNERE``)."""
        return self._parts(self.replay_buffer.sample(batch_size, env=self._vec_normalize_env))

    def _sample_recent(self, batch_size: int, c_k: int) -> list[BatchPart]:
        return self._parts(self.replay_buffer.sample_recent(batch_size, c_k, env=self._vec_normalize_env))


class RainbowLiteSLERE(RainbowLiteERE, DDQNSLNStepPERDueling):
    """
    Short / long term version of ``RainbowLiteERE``: ERE on the long term buffer only, the short term samples are the
    ones of ``DDQNSLNStepPERDueling`` in every update.

    See ``RainbowLiteERE`` and ``DDQNSLNStepPERDueling`` for the parameters.
    """

    replay_buffer_cls: ClassVar[type[ReplayBuffer]] = NStepShortLongTermPrioritizedEREReplayBuffer

    def _ere_buffer(self) -> Any:
        return self.replay_buffer.long_term_buffer

    def _parts(self, data: Any) -> list[BatchPart]:
        short, long = data
        return [
            self._short_part(short),
            BatchPart("long", long, self.replay_buffer.long_term_buffer, per_weights=True, suft=False),
        ]

    def _sample_uniform(self, batch_size: int) -> list[BatchPart]:
        return self._parts(self.replay_buffer.sample_short_and_long(batch_size, env=self._vec_normalize_env))

    def _sample_recent(self, batch_size: int, c_k: int) -> list[BatchPart]:
        return self._parts(self.replay_buffer.sample_short_and_long_recent(batch_size, c_k, env=self._vec_normalize_env))
