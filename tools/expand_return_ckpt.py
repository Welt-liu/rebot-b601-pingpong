#!/usr/bin/env python3
"""Start v4 from a v3 checkpoint although the joint window (the action range) and the critic's input changed:

  * actor: the policy's [-1, 1] actions are rescaled to the joint window, so a v3 action a means the target
    c3 + h3 * a (c = centre, h = half width per joint). With the v4 window the same target is a' = s * a + b,
    s = h3 / h4, b = (c3 - c4) / h4: the last layer, the noise std and the last-action inputs of the first layer are
    transformed so that the v4 actor commands exactly the v3 targets (clipped by the v4 window where it is narrower)
  * critic: the flags term grew by 3 (play-this-ball, target x, y): zero columns inserted there (the old value
    function at first), and its last-action inputs transformed like the actor's
  * optimizer: the Adam moments of the changed tensors restarted (the others and the learning rate kept)

    ~/miniforge3/envs/env_isaaclab3/bin/python tools/expand_return_ckpt.py <v3 model.pt> <out.pt>
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402

OBS_LAST_ACTION = slice(19, 25)  # actor obs: joint pos 6 | joint vel 6 | ball 7 | last action 6
CRIT_FLAGS_END = 6 + 6 + 3 + 3 + 3 + 3 + 6  # critic: q, dq, ball p, v, paddle p, n, flags(6) | bias 6 | last action 6
CRIT_NEW = 3


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    ck = torch.load(src, map_location="cpu", weights_only=False)
    L3 = torch.tensor(spec.RETURN.JOINT_LIMITS, dtype=torch.float32)
    L4 = torch.tensor(spec.RETURN_V4.JOINT_LIMITS, dtype=torch.float32)
    c3, h3 = L3.mean(1), (L3[:, 1] - L3[:, 0]) / 2
    c4, h4 = L4.mean(1), (L4[:, 1] - L4[:, 0]) / 2
    s, b = h3 / h4, (c3 - c4) / h4
    print("per joint: scale", s.numpy().round(3), "offset", b.numpy().round(3))

    A = ck["actor_state_dict"]
    A["mlp.6.weight"] = s[:, None] * A["mlp.6.weight"]
    A["mlp.6.bias"] = s * A["mlp.6.bias"] + b
    A["distribution.std_param"] = s * A["distribution.std_param"]
    W = A["mlp.0.weight"]  # input a' -> a = (a' - b) / s
    A["mlp.0.bias"] = A["mlp.0.bias"] - W[:, OBS_LAST_ACTION] @ (b / s)
    W[:, OBS_LAST_ACTION] = W[:, OBS_LAST_ACTION] / s
    A["mlp.0.weight"] = W

    C = ck["critic_state_dict"]
    Wc = C["mlp.0.weight"]
    n_in = Wc.shape[1]
    la = slice(n_in - 6, n_in)
    C["mlp.0.bias"] = C["mlp.0.bias"] - Wc[:, la] @ (b / s)
    Wc[:, la] = Wc[:, la] / s
    C["mlp.0.weight"] = torch.cat([Wc[:, :CRIT_FLAGS_END], torch.zeros(Wc.shape[0], CRIT_NEW), Wc[:, CRIT_FLAGS_END:]], 1)
    print(f"critic input {n_in} -> {C['mlp.0.weight'].shape[1]}")

    # optimizer: params = actor (std, mlp 0..6) then critic (mlp 0..6); restart the moments of what changed
    new_shapes = {0: A["distribution.std_param"].shape, 1: A["mlp.0.weight"].shape, 2: A["mlp.0.bias"].shape,
                  7: A["mlp.6.weight"].shape, 8: A["mlp.6.bias"].shape, 9: C["mlp.0.weight"].shape,
                  10: C["mlp.0.bias"].shape}
    st = ck["optimizer_state_dict"]["state"]
    for i, shp in new_shapes.items():
        st[i]["exp_avg"] = torch.zeros(shp)
        st[i]["exp_avg_sq"] = torch.zeros(shp)
    torch.save(ck, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
