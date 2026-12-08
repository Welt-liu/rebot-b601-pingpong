"""PPO for the table-tennis return task: same networks and algorithm as the bounce task (asymmetric actor-critic,
no observation normalization: the exported actor eats raw observations on the robot), but a 10x smaller entropy
bonus. lob_v0 (entropy 0.005): hit rate / return score flat from iteration ~300 while the action noise std went
0.72 -> 1.44 -- the actions are clipped to [-1, 1], so more noise cost the policy almost nothing and the entropy
bonus kept pushing it up. lob_v1 continues from lob_v0's iteration 300 with 0.0005."""

from isaaclab.utils import configclass

from rebot_lab.tasks.bounce.agents.rsl_rl_ppo_cfg import BouncePPORunnerCfg


@configclass
class ReturnPPORunnerCfg(BouncePPORunnerCfg):
    max_iterations = 3000
    experiment_name = "rebot_b601_return"

    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        self.algorithm.entropy_coef = 0.0005
