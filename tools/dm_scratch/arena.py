"""Offline-only Isaac Lab DM scene. No imports from hardware control."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/dm_identify'))
import closed_loop as cl
from closed_isaac import Arm, USD_DIR, checked_usd, scene_cfg, configure, TwoMass, spec, t
from rebot_lab.compat import write_joint_state, write_root_state

COR = .75
LO, HI = cl.B.JOINT_LIMITS.T
H = cl.DT/cl.SUB


class Arena(Arm):
    """Reuse frozen assets and TwoMass. Each lane can reset independently."""
    @torch.inference_mode()
    def __init__(self, n, seed):
        from isaaclab.app import launch_simulation
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext
        from isaaclab.sim.utils.stage import use_stage
        from rebot_lab.tasks.bounce.bounce_v5_env_cfg import BounceV10EnvCfg

        self.setup = s = cl.conditions(n,seed)
        self.shape = (n,6)
        cfg = scene_cfg(checked_usd(USD_DIR), s)
        cfg.scene.num_envs = n
        cfg.sim.dt = H
        cfg.sim.gravity = (0.,0.,-9.81)
        cfg.scene.ball = BounceV10EnvCfg().scene.ball
        cfg.scene.ball.init_state.pos = (0.,-.55,1.)
        # URDF paddle material has zero restitution. The maximum sets the pair.
        mat = cfg.scene.ball.spawn.physics_material
        mat.restitution = COR
        mat.restitution_combine_mode = "max"
        cfg.scene.ball.spawn.rigid_props.linear_damping = .25
        configure(cfg.scene.robot,s['params'])
        with ExitStack() as stack:
            stack.enter_context(launch_simulation(cfg, {"physics":"ovphysx"}))
            self.sim = SimulationContext(cfg.sim)
            stack.callback(self.sim.clear_instance)
            with use_stage(self.sim.stage):
                self.scene = InteractiveScene(cfg.scene)
                self.sim.register_interactive_scene(self.scene)
                self.sim.reset()
                self.scene.update(dt=H)
            self.arm, self.sphere = self.scene["robot"], self.scene["ball"]
            self.data = self.arm.data
            self.origins = t(self.data.root_pos_w).clone()
            self._check(s['kp'],s['kd'],s['params'])
            self.start_time = self.sim.physics_manager.get_simulation_time()
            self.ticks = 0
            # Imported USD uses the task window as a link stop. Only J2 has
            # a documented spurious impact. Never change the policy window.
            self.bounds = t(self.data.joint_pos_limits).clone()
            self.bounds[:,1] = self._tensor(spec.URDF_JOINT_LIMITS[1])
            self.arm.write_joint_position_limit_to_sim_index(limits=self.bounds)
            torch.testing.assert_close(t(self.data.joint_pos_limits),self.bounds)
            print('Sim J2 link / action',self.bounds[0,1].tolist(),cl.B.JOINT_LIMITS[1],flush=True)
            self.drive = TwoMass(s['params'],s['kp'],s['kd'],spec.EFFORT_LIMIT,device=self.sim.device)
            q = self._tensor(s['q0'])
            u = torch.zeros_like(q)
            write_joint_state(self.arm,q,u)
            link = self.drive.reset(q,u,t(self.data.gravity_compensation_forces))
            write_joint_state(self.arm,link,u)
            self.previous = self._tensor(np.tile(cl.HOME,(n,1)))
            self._record()
            self.rest_target = self.previous.clone()
            for _ in range(cl.SETTLE):
                self.advance(self.rest_target)
            self.rest = self._state.clone()
            self.s0 = t(self.sphere.data.default_root_state).clone()
            self.rand = {}
            fitted = json.loads(cl.PARAM.read_text())['model_selection']['results']['J2J3']['test']['params']
            for field, idx in (('inertia',[0,1]),('stiffness',[10,12]),('damping',[11,13])):
                p = getattr(self.drive,field)
                self.rand[field] = (p.clone(),self._tensor(np.array(fitted)[idx])-p)
                setattr(self.drive,field,p.repeat(n,1))
            self._stack = stack.pop_all()

    @torch.inference_mode()
    def reset_lanes(self, ids, positions, velocities, mix):
        # Reuse one gravity-settled snapshot. Match elastic preload on J2/J3
        # when stiffness changes. No simulator-wide reset during PPO updates.
        idx = torch.as_tensor(ids,dtype=torch.int32,device=self.sim.device)
        lam = self._tensor(mix[:,None])
        for name,(p,delta) in self.rand.items():
            getattr(self.drive,name)[idx] = p + lam*delta
        init = self.rest[idx]
        q,v,link,dlink = init.chunk(4,1)
        self.drive.theta[idx] = q[:,1:3]
        self.drive.omega[idx] = v[:,1:3]
        self.previous[idx] = self.rest_target[idx]
        link = link.contiguous().clone()
        link[:,1:3] = q[:,1:3] + (link[:,1:3]-q[:,1:3])*self.rand['stiffness'][0]/self.drive.stiffness[idx]
        write_joint_state(self.arm,link,dlink.contiguous(),env_ids=idx)
        ball = self.s0[idx]
        ball[:,:3] = self.origins[idx]+self._tensor(positions)
        ball[:,7:10] = self._tensor(velocities)
        ball[:,10:] = 0.
        write_root_state(self.sphere,ball,env_ids=idx)
        self._state[idx] = torch.cat((q,v,link,dlink),1)
        return tuple(np.split(self._state[idx].cpu().numpy().astype(float),4,axis=1))

    @torch.inference_mode()
    def advance(self,command):
        # Same 10 rotor/contact updates as closed_isaac.Arm; copy only the
        # final state rather than 10 full diagnostic tensors every servo tick.
        data = self.data
        for k in range(cl.SUB):
            tau,_ = self.drive.advance(t(data.joint_pos),t(data.joint_vel),command,self.previous,k*H,H)
            self.arm.actuators.target_command.set_effort_index(value=tau)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=H)
        self.previous = command
        self._record()
        self.ticks += 1

    @torch.inference_mode()
    def tick(self,sent):
        self.advance(self._tensor(sent))
        data = self.sphere.data
        state = torch.cat((self._state,t(data.root_pos_w)-self.origins,t(data.root_lin_vel_w)),1)
        return np.split(state.cpu().numpy().astype(float),5,axis=1)

    @torch.inference_mode()
    def rebound_spread(self,idx,v):
        ids = torch.as_tensor(idx,dtype=torch.int32,device=self.sim.device)
        twist = t(self.sphere.data.root_com_vel_w)[ids].clone()
        twist[:,:3] = self._tensor(v)
        self.sphere.write_root_velocity_to_sim_index(root_velocity=twist.contiguous(),env_ids=ids)
