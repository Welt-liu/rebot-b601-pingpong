"""EMA joint-position action with a random command delay (sim2real).

Real robot: policy -> PC -> USB-CAN -> motor. The new joint target reaches the motor some
milliseconds after the policy produced it. An implicit (PhysX) PD drive cannot model that, so
we delay the *target* instead: targets are pushed into a ring buffer every physics step and
the value from `delay` physics steps ago is sent to the PD drive. The delay is sampled per
environment at every reset from `delay_range` (domain randomization), so the policy learns to
be robust to whatever latency the real setup has.
"""

# =====================================================================================================================
# 【注】文件导读（中文注释是后加的，只加了注释，代码没动）
# 自定义的动作项，继承 Isaac Lab 自带的 EMAJointPositionToLimitsAction。父类已经做了：
#   策略输出 [-1, 1] → 映射到关节窗口 → EMA 平滑，结果存在 self.processed_actions（每个策略步算一次）
# 这里在“把目标交给电机”（apply_actions，每个物理步 5 ms 调一次）时加上真机才有的几件事：
#   ① 指令延迟：目标先进环形缓冲区，取 delay 个物理步之前的那个（每回合随机）
#   ② 固定偏差 _bias：每回合每个关节一个常值，模拟零位 / 调平误差；v10 里对策略隐藏
#   ③ 目标限速 max_target_rate：目标每秒最多变 6 rad，和真机驱动做的一样
#   ④ 关节摩擦：把摩擦力矩换算成目标角的偏移 −tau / kp（对 PhysX 的隐式 PD 是等价的）
# 这些参数都是在 bounce_v5_env_cfg.py 里设置的；v0 只用了 ①。
# =====================================================================================================================

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import EMAJointPositionToLimitsActionCfg
from isaaclab.envs.mdp.actions.joint_actions_to_limits import EMAJointPositionToLimitsAction
from isaaclab.utils import configclass

from ..compat import set_joint_position_target, t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedEMAJointPositionToLimitsAction(EMAJointPositionToLimitsAction):
    cfg: DelayedEMAJointPositionToLimitsActionCfg

    def __init__(self, cfg: DelayedEMAJointPositionToLimitsActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        lo, hi = cfg.delay_range
        if lo < 0 or hi < lo:
            raise ValueError(f"invalid delay_range {cfg.delay_range}")
        self._max_delay = int(hi)
        # [num_envs, max_delay + 1, num_joints]; index 0 = newest
        # 【注】_target_history：每个环境最近 max_delay + 1 个物理步的关节目标，第 0 个是最新的
        self._target_history =torch.zeros(self.num_envs, self._max_delay + 1, self.action_dim, device=self.device)
        self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._env_index = torch.arange(self.num_envs, device=self.device)
        self._bias = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        # joint friction (v5): applied as a target offset -tau_f / kp -- exact for the implicit PD drive
        self._fric_c = torch.tensor(cfg.friction_c, device=self.device).float() if cfg.friction_c else None
        self._fric_v = torch.tensor(cfg.friction_v, device=self.device).float() if cfg.friction_v else None
        self._fric_scale = torch.zeros(self.num_envs, 1, device=self.device)
        self._limited = None  # rate-limited target (v5)
        # v4 (return): the motion-zone wall -- a target that puts the paddle centre outside cfg.wall_zone is not
        # taken, the previous target stays (the deploy does exactly the same)
        self._wall_fk = None
        self.wall_hit = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if cfg.wall_zone is not None:
            from ..fk_torch import TorchChainFK

            self._wall_fk = TorchChainFK(cfg.wall_urdf, cfg.wall_tip, self.device)

    def process_actions(self, actions: torch.Tensor):
        if self._wall_fk is None:
            super().process_actions(actions)
            return
        from .table_tennis import sector_out_dist

        prev = self._prev_applied_actions.clone()
        super().process_actions(actions)  # EMA + clamp to the window; the EMA state = the new target
        c, _ = self._wall_fk(self._processed_actions)
        bad = sector_out_dist(c, self.cfg.wall_zone) > 0.0
        self._processed_actions[:] = torch.where(bad[:, None], prev, self._processed_actions)
        self._prev_applied_actions[:] = self._processed_actions
        self.wall_hit = bad

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)  # sets the EMA state to the current joint positions
        if env_ids is None:
            env_ids = self._env_index
        elif isinstance(env_ids, slice):  # Isaac Lab 3.0 passes slice(None) for "all"
            env_ids = self._env_index[env_ids]
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        # fill the history with the current position so a delayed target never "jumps" after reset
        self._target_history[env_ids] = self._prev_applied_actions[env_ids].unsqueeze(1)
        # 【注】每个新回合重新抽：延迟步数、各关节固定偏差、摩擦倍数（域随机化）
        lo, hi = self.cfg.delay_range
        self._delay[env_ids] = torch.randint(int(lo), int(hi) + 1, (len(env_ids),), device=self.device)
        std = torch.as_tensor(self.cfg.target_bias_std, dtype=torch.float32, device=self.device)  # scalar or per joint
        if bool((std > 0.0).any()):
            self._bias[env_ids] = std * torch.randn(len(env_ids), self.action_dim, device=self.device)
        if self._fric_c is not None:
            lo, hi = self.cfg.friction_scale_range
            self._fric_scale[env_ids] = lo + (hi - lo) * torch.rand(len(env_ids), 1, device=self.device)
        if self.cfg.max_target_rate > 0.0:
            if self._limited is None:
                self._limited = self._prev_applied_actions.clone()
            self._limited[env_ids] = self._prev_applied_actions[env_ids]

    def apply_actions(self):
        # called once per physics step (decimation times per policy step)
        # 【注】① 延迟 + 固定偏差：新目标压进缓冲区最前面，取 delay 步之前的那个，再加上本回合的偏差
        self._target_history = torch.roll(self._target_history, shifts=1, dims=1)
        self._target_history[:, 0] = self.processed_actions
        delayed = self._target_history[self._env_index, self._delay] + self._bias
        # 【注】② 限速：每个物理步，发给电机的目标最多移动 max_target_rate × 5 ms
        if self.cfg.max_target_rate > 0.0:  # the real driver moves its sent target at most this fast
            if self._limited is None:
                self._limited = delayed.clone()
            step = self.cfg.max_target_rate * self._env.physics_dt
            self._limited = self._limited + torch.clamp(delayed - self._limited, -step, step)
            delayed = self._limited
        # 【注】③ 摩擦：tau_f = 倍数 × (库仑 × tanh(v / 0.03) + 粘性 × v)，tanh 是平滑版的“符号函数”；
        #       PD 力矩 = kp × (目标 − q) − kd × dq，所以把目标减去 tau_f / kp，就相当于多了一个反向的摩擦力矩
        if self._fric_c is not None:
            v = t(self._asset.data.joint_vel)[:, self._joint_ids]
            kp = t(self._asset.data.joint_stiffness)[:, self._joint_ids]
            tau_f = self._fric_scale * (self._fric_c * torch.tanh(v / 0.03) + self._fric_v * v)
            delayed = delayed - tau_f / kp.clamp(min=1.0)
        # 【注】④ 交给 PhysX 的 PD 驱动（assets.py 里定义的隐式执行器），接下来这个物理步按它算力矩
        set_joint_position_target(self._asset, delayed, joint_ids=self._joint_ids)


@configclass
class DelayedEMAJointPositionToLimitsActionCfg(EMAJointPositionToLimitsActionCfg):
    class_type: type = DelayedEMAJointPositionToLimitsAction

    delay_range: tuple[int, int] = (0, 0)
    """Min / max command delay in PHYSICS steps (inclusive), sampled per env at reset."""

    target_bias_std: float | tuple = 0.0
    """Std (rad) of a constant per-episode offset added to every joint target (a scalar, or one per joint): stands in
    for the real arm's static errors. With the policy observation mdp.joint_pos_rel_believed it is a HIDDEN joint zero
    error (v10): the drive reaches target + bias while the policy reads q - bias, so the real paddle is tilted against
    what the policy believes (a wrong leveling offset / a tilted base). 0 = off."""

    max_target_rate: float = 0.0
    """rad/s: the joint target sent to the drive changes at most this fast (like the real driver). 0 = off."""

    friction_c: tuple = ()
    """Coulomb joint friction (Nm per joint) applied as tau = c tanh(v / 0.03) + fv v, opposing the motion. () = off."""

    friction_v: tuple = ()
    """Viscous joint friction (Nm s/rad per joint)."""

    friction_scale_range: tuple[float, float] = (1.0, 1.0)
    """Per-episode random scale of the friction above."""

    wall_zone: dict | None = None
    """v4 return: a cylindrical sector {"r", "phi_deg", "z"} the commanded paddle centre must stay in (targets that
    leave it are dropped, the previous one stays). None = off."""

    wall_urdf: str = ""
    """URDF for the wall's forward kinematics (the robot's)."""

    wall_tip: str = "paddle"


# 【注】v10 用的关节角观测 = 真实关节角 − 初始姿态 − 偏差 b。电机到的是 target + b，策略读到的是 q − b，
#       所以在策略看来指令和读数是自洽的，只是拍面的真实朝向和它以为的不一样（它看不见 b）。
def joint_pos_rel_believed(env, action_name: str = "arm_action"):
    """Joint positions relative to the defaults AS THE POLICY READS THEM when every joint's zero is off by the action
    term's per-episode bias (target_bias_std): q - bias (bounce v10). The drive reaches target + bias, so in the
    policy's belief everything is consistent, only the real paddle orientation differs (it is hidden)."""
    from isaaclab.envs.mdp import joint_pos_rel

    q = joint_pos_rel(env).clone()
    term = env.action_manager.get_term(action_name)
    ids = term._joint_ids
    if isinstance(ids, slice):
        q = q - term._bias
    else:
        q[:, ids] = q[:, ids] - term._bias
    return q
