from typing import Optional, TypeVar, Union

import torch as th
from torch.nn import functional as F

from stable_baselines3.common.type_aliases import MaybeCallback, ReplayBufferSamples
from stable_baselines3.td3.td3_sl import TD3SL

SelfTD3SLQ1 = TypeVar("SelfTD3SLQ1", bound="TD3SLQ1")


class TD3SLQ1(TD3SL):
    """
    ``TD3SL`` with the SUFT term on the first critic only, the one the actor is trained with:

        tf_lambda * (Q1 - Q1_old)^2

    ``TD3SL`` uses tf_lambda * [(Q1 - Q1_old)^2 + (Q2 - Q2_old)^2]. Everything else is inherited unchanged:
    both critics still have the TD loss, and the SUFT term is only added for the short term samples.

    Same parameters as ``TD3SL``.
    """

    def calculate_critic_loss(
        self, replay_data: Optional[ReplayBufferSamples], is_short: bool
    ) -> Union[th.Tensor, float]:
        # is_short=False: the TD loss of both critics, without the SUFT term of TD3SL
        critic_loss = super().calculate_critic_loss(replay_data, False)
        if replay_data is not None and is_short and self.tf_lambda > 0:
            current_q1 = self.critic.q1_forward(replay_data.observations, replay_data.actions)
            critic_loss = critic_loss + self.tf_lambda * F.mse_loss(current_q1, replay_data.old_values1, reduction="sum")
        return critic_loss

    def learn(
        self: SelfTD3SLQ1,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 4,
        tb_log_name: str = "TD3SLQ1",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfTD3SLQ1:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )
