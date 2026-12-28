from typing import Optional, TypeVar, Union

import torch as th
from torch.nn import functional as F

from stable_baselines3.common.type_aliases import MaybeCallback, ReplayBufferSamples
from stable_baselines3.sac.sac_sl import SACSL

SelfSACSLMin = TypeVar("SelfSACSLMin", bound="SACSLMin")


class SACSLMin(SACSL):
    """
    ``SACSL`` with the SUFT term on the smaller of the two critics, the value the actor is trained with:

        tf_lambda * 0.5 * (min(Q1, Q2) - min(Q1_old, Q2_old))^2

    ``SACSL`` uses tf_lambda * [0.5 * (Q1 - Q1_old)^2 + 0.5 * (Q2 - Q2_old)^2]. The minimum is taken per sample,
    separately for the current and for the old values, so for each sample only the critic that is smaller now gets the
    gradient of the SUFT term. The 0.5 is the one of the SAC critic loss (and of the SUFT term of ``SACSL``).
    Everything else is inherited unchanged: both critics still have the TD loss,
    and the SUFT term is only added for the short term samples.

    Same parameters as ``SACSL``.
    """

    def calculate_critic_loss(
        self, replay_data: Optional[ReplayBufferSamples], is_short: bool, ent_coef: th.Tensor
    ) -> Union[th.Tensor, float]:
        # is_short=False: the TD loss of both critics, without the SUFT term of SACSL
        critic_loss = super().calculate_critic_loss(replay_data, False, ent_coef)
        if replay_data is not None and is_short and self.tf_lambda > 0:
            current_q_values = th.cat(self.critic(replay_data.observations, replay_data.actions), dim=1)
            min_q_values, _ = th.min(current_q_values, dim=1, keepdim=True)
            min_old_values = th.min(replay_data.old_values1, replay_data.old_values2)
            critic_loss = critic_loss + self.tf_lambda * 0.5 * F.mse_loss(min_q_values, min_old_values, reduction="sum")
        return critic_loss

    def learn(
        self: SelfSACSLMin,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 4,
        tb_log_name: str = "SACSLMin",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfSACSLMin:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )
