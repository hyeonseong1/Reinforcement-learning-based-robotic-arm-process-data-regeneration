#!/usr/bin/env python3
"""PPO control that learns to reproduce the original demonstration trajectories.

Motivation: Behavior Cloning fails in closed loop because of covariate shift —
trained on demonstration states, it diverges on its own rollout states. Instead
we train a PPO agent *in the PyBullet scene* whose reward is high when its rollout
stays close to the original trajectory. Because PPO optimizes on its own rollout
distribution, it directly maximizes closed-loop tracking, so it should generate
trajectories similar to the originals and raise the goal-reach success rate.

Validation = the original demonstrations themselves (we measure how well the
learned policy reproduces them, closed loop). For a fair head-to-head, the same
demos are also used to train a BC policy and both are evaluated closed loop.

Environment is the collision-aware kinematic PyBullet env (dataset URDFs carry no
inertial data, so full dynamics are not meaningful — see bc_robot/pybullet_env.py).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from path_utils import data_path, project_path

from bc_robot.data import (
    FeatureSpec,
    annotate_phase,
    build_state,
    collect_task_vocab,
    find_robot_csv_files,
    q_from_row,
    read_robot_csv,
    transitions_from_rows,
)
from bc_robot.grouping import filter_six_axis_files, group_info_for_csv
from bc_robot.model import make_mlp, make_simba, require_torch
from bc_robot.pybullet_env import RobotSceneEnv

NUM_JOINTS = 6


def parse_args():
    p = argparse.ArgumentParser(description="PPO that reproduces original robot trajectories.")
    p.add_argument("--data-root", default="Dataset")
    p.add_argument("--output-dir", default="outputs/ppo")
    p.add_argument("--process", default="AA")
    p.add_argument("--robot-substr", default="Doosan_H2017")
    p.add_argument("--robot-exact", action="store_true",
                   help="Match robot_key exactly instead of by substring. Excludes multi-robot cells "
                        "(e.g. EE 'Doosan_H2017+Doosan_H2515') so a single-robot run stays single-robot.")
    p.add_argument("--num-demos", type=int, default=3, help="Original demos to reproduce/evaluate on.")
    p.add_argument("--split", default="Validation", choices=["Training", "Validation"],
                   help="Which split to draw the reproduced (open-book) demos from. Use Training to match IRPO's train files.")
    p.add_argument("--heldout-split", default="Validation", choices=["Training", "Validation"],
                   help="Split for held-out generalization demos (should differ from --split).")
    p.add_argument("--num-heldout", type=int, default=3, help="Held-out demos for generalization eval (0 to disable).")
    p.add_argument("--experience-rollouts", type=int, default=10,
                   help="PPO closed-loop rollouts per demo to save as experience.json for IRPO seeding (0=off).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--action-mode", default="next_joint", choices=["delta_joint", "next_joint"],
                   help="Policy action space. next_joint = absolute target joint angles (DeepMimic-style "
                        "PD set-point; per-step errors do not integrate into drift). delta_joint = "
                        "joint increments (errors accumulate through the state).")
    p.add_argument("--reach-threshold-deg", type=float, default=5.0)
    p.add_argument("--max-step-deg", type=float, default=20.0)
    p.add_argument("--max-rows", type=int, default=None)
    # PPO
    p.add_argument("--ppo-updates", type=int, default=80)
    p.add_argument("--rollout-steps", type=int, default=2048)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    # 1e-5 / 2 epochs: with a near-flat dense reward and tiny policy std, more aggressive
    # settings overfit per-update advantage noise (policy churn) and erode the warm-started
    # optimum — the high-capacity SimBa actor collapsed outright (lr 1e-4: 30.4 deg, 3e-5:
    # 9.5 deg, 1e-5: 1.3 deg at the full budget). Applied to every method for symmetry.
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--target-kl", type=float, default=0.02, help="Early-stop PPO epochs if approx KL exceeds this.")
    p.add_argument("--entropy-coef", type=float, default=0.0)
    p.add_argument("--bc-reg-coef", type=float, default=1.0, help="IRPO-style anchor to the frozen BC policy.")
    p.add_argument("--critic-warmup", type=int, default=8,
                   help="Initial PPO updates that train only the critic (policy frozen). Prevents the "
                        "random-init value function from corrupting the BC-warm-started actor at the "
                        "offline->online transition.")
    p.add_argument("--reward-tau-deg", type=float, default=10.0)
    p.add_argument("--reward-tau-final-deg", type=float, default=4.0,
                   help="Reward sharpness anneals tau-deg -> this over training (tighter tracking).")
    p.add_argument("--start-noise-deg", type=float, default=2.0, help="Start perturbation during PPO training.")
    p.add_argument("--explore-noise-deg", type=float, default=1.0,
                   help="Initial exploration std in physical degrees (converted to per-joint normalized "
                        "log-std). Keeps exploration meaningful regardless of action-space scaling.")
    # DeepMimic-style motion-imitation ingredients (Peng et al., SIGGRAPH 2018):
    # phase observation + reference state initialization + early termination.
    p.add_argument("--no-rsi", action="store_true",
                   help="Disable reference state initialization (training episodes then always start at t=0).")
    p.add_argument("--rsi-prob", type=float, default=0.5,
                   help="Fraction of training episodes that start at a random reference point; the rest "
                        "start at t=0 like the evaluation rollout (keeps the training distribution "
                        "anchored to the evaluated full-episode rollout).")
    p.add_argument("--et-deg", type=float, default=30.0,
                   help="Early-terminate a training episode when track error exceeds this many degrees (0=off).")
    # IRPO mode (strict superset of plain PPO): SimBa actor + cross-demo offline warm-start
    # + iterative demonstration boosting. Defaults keep the plain-PPO baseline unchanged.
    p.add_argument("--method-name", default="ppo", help="Label for logs/outputs (e.g. ppo or irpo).")
    p.add_argument("--arch", default="mlp", choices=["mlp", "simba"],
                   help="Actor architecture. 'simba' enables the IRPO SimBa network.")
    p.add_argument("--simba-hidden", type=int, default=256)
    p.add_argument("--simba-blocks", type=int, default=2)
    p.add_argument("--simba-expansion", type=int, default=4)
    p.add_argument("--seed-experience", default=None,
                   help="PPO experience.json to add to each policy's offline warm-start (cross-demo).")
    p.add_argument("--boost-iters", type=int, default=0,
                   help="IRPO demonstration-boosting rounds after the main PPO phase (0=plain PPO).")
    p.add_argument("--boost-updates", type=int, default=20, help="PPO updates per boosting round.")
    p.add_argument("--boost-rollouts", type=int, default=8, help="Rollouts sampled per boosting round.")
    p.add_argument("--boost-keep", type=int, default=3, help="Best rollouts admitted per boosting round.")
    p.add_argument("--boost-epochs", type=int, default=8, help="BC fine-tune epochs on admitted rollouts.")
    # BC baseline
    p.add_argument("--bc-epochs", type=int, default=60)
    return p.parse_args()


def load_seed_experience(path):
    """Load PPO experience.json -> list of (demo_name, obs-row trajectory).

    Trajectories are tagged with the demo they were rolled out on so IRPO can seed each
    per-demo policy with experience from the *same* demonstration only: the three demos
    share process/robot but have different phase->pose mappings, so pooling them gives
    the warm-start contradictory targets. Untagged (legacy) trajectories get demo=None.
    """
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        print(f"[warning] --seed-experience {path} not found; training without it.")
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for traj in data.get("trajectories", []):
        if isinstance(traj, dict):
            demo, rows = traj.get("demo"), traj.get("rows", [])
        else:
            demo, rows = None, traj
        if isinstance(rows, list) and len(rows) >= 2:
            out.append((demo, annotate_phase(rows)))
    return out


def main():
    args = parse_args()
    args.data_root = str(data_path(args.data_root))
    torch, nn = require_torch()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else (args.device if args.device != "auto" else "cpu"))
    out = project_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prepared = out / "prepared_urdf"

    files = select_files(args)
    print(f"[PPO] process={args.process} robot~{args.robot_substr} demos={len(files)} device={device}")
    if not files:
        raise SystemExit("No matching demos; adjust --process/--robot-substr.")

    # include_phase: time-indexed tracking. Without it the policy is memoryless and a
    # trajectory that revisits similar joint states at different times is ambiguous
    # (state aliasing). Phase is a clock, not a reference pose — no oracle set-point.
    spec = FeatureSpec(action_mode=args.action_mode, angle_unit="degrees",
                       include_phase=True, phase_fourier=8, include_dynamics=False, include_ee=False,
                       task_vocab=collect_task_vocab(files))

    heldout = select_heldout(args)
    print(f"[PPO] open-book demos={len(files)} held-out demos={len(heldout)} "
          f"(open-book split={args.split}, held-out split={args.heldout_split})")

    def heldout_eval(policy):
        # Generalization: run the trained policy on unseen demos (closed-loop reproduce).
        return [m for hf in heldout if (m := reproduce_on(args, policy, hf, spec, prepared)) is not None]

    seed_trajs = load_seed_experience(args.seed_experience)
    if seed_trajs:
        print(f"[{args.method_name}] offline warm-start seeded with {len(seed_trajs)} "
              f"experience trajectories from {args.seed_experience}")

    results = []
    experience = []  # PPO-generated trajectories for IRPO seeding
    checkpoints = {}  # per-demo deployable policies for simulate.py / evaluate.py
    for i, f in enumerate(files, 1):
        rows = read_robot_csv(f)
        if args.max_rows:
            rows = rows[: args.max_rows + 1]
        if len(rows) < 2:
            continue
        annotate_phase(rows)
        print(f"\n=== demo {i}/{len(files)}: {f.name} (len={len(rows)}) ===")

        bc, bc_policy = bc_reproduce(torch, nn, args, f, rows, spec, prepared, device)
        ppo, ppo_policy, ppo_ckpt = ppo_reproduce(torch, nn, args, f, rows, spec, prepared, device, seed_trajs=seed_trajs)
        checkpoints[f.name] = ppo_ckpt
        bc["heldout"] = heldout_eval(bc_policy)
        ppo["heldout"] = heldout_eval(ppo_policy)
        experience.extend(collect_experience(args, ppo_policy, f, rows, spec, prepared, args.seed + i))
        bc_ho = statistics.mean([h["track_mae"] for h in bc["heldout"]]) if bc["heldout"] else float("nan")
        ppo_ho = statistics.mean([h["track_mae"] for h in ppo["heldout"]]) if ppo["heldout"] else float("nan")
        print(f"  BC : open-book track_MAE={bc['track_mae']:.1f}deg | held-out track_MAE={bc_ho:.1f}deg")
        print(f"  PPO: open-book track_MAE={ppo['track_mae']:.1f}deg | held-out track_MAE={ppo_ho:.1f}deg")
        results.append({"demo": f.name, "len": len(rows), "bc": bc, "ppo": ppo})

    summary = aggregate(results)
    (out / "ppo_results.json").write_text(
        json.dumps({"summary": summary, "per_demo": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    if checkpoints:
        # Deployable bundle for simulate.py / evaluate.py. Each demo gets its own
        # phase-conditioned tracking policy; the default is the best open-book demo
        # (per-demo policies do not generalize to unseen demos — see result.md).
        best_demo = min(results, key=lambda r: r["ppo"]["track_mae"])["demo"]
        torch.save({
            "policy_type": "demo_grouped",
            "method": args.method_name,
            "demos": checkpoints,
            "default_demo": best_demo,
        }, out / "policy.pt")
        print(f"Saved deployable policy bundle ({len(checkpoints)} demos, default={best_demo}) -> {out / 'policy.pt'}")

    if experience:
        exp_path = out / "experience.json"
        exp_path.write_text(json.dumps(
            {"source": "ppo_baseline", "process": args.process, "robot_substr": args.robot_substr,
             "num_trajectories": len(experience), "trajectories": experience},
            ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {len(experience)} PPO experience trajectories -> {exp_path}")
    print("\n=== Summary: closed-loop track MAE vs original (deg) ===")
    print(f"{'method':<6}{'open-book':>12}{'held-out':>12}{'reach@5(ob)':>14}")
    for m in ("bc", "ppo"):
        s = summary[m]
        print(f"{m:<6}{s['track_mae']:>12.1f}{s['heldout_track_mae']:>12.1f}{s['subtask_reach']:>14.3f}")
    print(f"\nSaved {out / 'ppo_results.json'}")


# ----------------------------------------------------------------------- files

def _robot_process_match(args, dr, f):
    info = group_info_for_csv(dr, f, "process_robot")
    proc_ok = args.process in (info.process_code or "")
    robot_key = info.robot_key or ""
    robot_ok = (robot_key == args.robot_substr) if args.robot_exact else (args.robot_substr in robot_key)
    return proc_ok and robot_ok


def select_files(args):
    dr = Path(args.data_root)
    # demos to reproduce: drawn from --split so PPO can share the same files as IRPO.
    va = [f for f in filter_six_axis_files(dr, find_robot_csv_files(dr, args.split))
          if _robot_process_match(args, dr, f)]
    return va[: args.num_demos]


def select_heldout(args):
    """Generalization demos: same process/robot, but a different split (unseen)."""
    if args.num_heldout <= 0:
        return []
    dr = Path(args.data_root)
    hs = [f for f in filter_six_axis_files(dr, find_robot_csv_files(dr, args.heldout_split))
          if _robot_process_match(args, dr, f)]
    return hs[: args.num_heldout]


def reproduce_on(args, policy, csv_path, spec, prepared):
    """Closed-loop reproduce an arbitrary demo with a trained policy (for held-out eval)."""
    rows = read_robot_csv(csv_path)
    if args.max_rows:
        rows = rows[: args.max_rows + 1]
    if len(rows) < 2:
        return None
    annotate_phase(rows)
    return eval_closed_loop(args, csv_path, rows, spec, prepared, policy)


def collect_experience(args, policy, csv_path, rows, spec, prepared, seed):
    """Roll out the trained policy N times (noisy start) and return the obs-row trajectories.

    The env emits rows in the same column format IRPO consumes, so these trajectories can
    seed IRPO's iteration-0 BC dataset directly (demonstration boosting from PPO experience).
    """
    import random
    n = args.experience_rollouts
    if n <= 0:
        return []
    env = RobotSceneEnv(args.data_root, csv_path, rows, spec, prepared, max_step_deg=args.max_step_deg)
    ref_q = [q_from_row(r, spec) for r in rows]
    rng = random.Random(seed)
    start_noise = math.radians(args.start_noise_deg)
    trajectories = []
    try:
        for _ in range(n):
            start = [ref_q[0][j] + rng.gauss(0.0, start_noise) for j in range(NUM_JOINTS)]
            obs = env.reset(start)
            traj = [obs]
            done = False
            while not done:
                obs, _r, done, _info = env.step(policy(obs))
                traj.append(obs)
            if len(traj) >= 2:
                trajectories.append({"demo": csv_path.name, "rows": traj})
    finally:
        env.close()
    return trajectories


# ------------------------------------------------------------------ BC baseline

def bc_reproduce(torch, nn, args, csv_path, rows, spec, prepared, device):
    states, actions, _, _ = transitions_from_rows(rows, spec, "demo")
    x = torch.tensor(states, dtype=torch.float32)
    y = torch.tensor(actions, dtype=torch.float32)
    xm, xs = x.mean(0).to(device), x.std(0, unbiased=False).clamp_min(1e-6).to(device)
    ym, ys = y.mean(0).to(device), y.std(0, unbiased=False).clamp_min(1e-6).to(device)
    model = make_mlp(x.shape[1], y.shape[1], [256, 256, 128], activation="relu").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.MSELoss()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=512, shuffle=True)
    model.train()
    for _ in range(args.bc_epochs):
        for xb, yb in loader:
            xb = (xb.to(device) - xm) / xs
            yb = (yb.to(device) - ym) / ys
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()

    def policy(obs_row):
        with torch.no_grad():
            xx = torch.tensor([build_state(obs_row, spec)], dtype=torch.float32, device=device)
            xx = (xx - xm) / xs
            a = model(xx) * ys + ym
        return a.squeeze(0).cpu().tolist()

    return eval_closed_loop(args, csv_path, rows, spec, prepared, policy), policy


# ------------------------------------------------------------------------- PPO

def build_actor_net(args, obs_dim, act_dim, device):
    """Actor network: tanh-MLP for plain PPO, SimBa for IRPO mode (--arch simba)."""
    if getattr(args, "arch", "mlp") == "simba":
        return make_simba(obs_dim, act_dim, hidden_dim=args.simba_hidden,
                          num_blocks=args.simba_blocks, expansion=args.simba_expansion).to(device)
    return make_mlp(obs_dim, act_dim, [256, 256], activation="tanh").to(device)


class ActorCritic:
    def __init__(self, torch, nn, obs_dim, act_dim, device, act_mean, act_std, init_log_std=-1.0, args=None):
        self.torch, self.nn = torch, nn
        self.actor = build_actor_net(args, obs_dim, act_dim, device)
        self.critic = make_mlp(obs_dim, 1, [256, 256], activation="tanh").to(device)
        if args is not None and getattr(args, "explore_noise_deg", 0) > 0:
            # Per-joint log-std so the *physical* exploration noise is explore-noise-deg,
            # independent of how widely each joint sweeps (= act_std scaling).
            noise = torch.full((act_dim,), math.radians(args.explore_noise_deg), device=device)
            init = torch.log((noise / act_std.clamp_min(1e-6)).clamp(1e-3, 1.0))
            self.log_std = nn.Parameter(init)
        else:
            self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std), device=device))
        # The actor operates in a normalized action space; raw env deltas = a*std+mean.
        self.act_mean = act_mean
        self.act_std = act_std
        self.device = device

    def raw(self, a_norm):
        return a_norm * self.act_std + self.act_mean

    def parameters(self):
        return list(self.actor.parameters()) + list(self.critic.parameters()) + [self.log_std]

    def dist(self, obs):
        mean = self.actor(obs)
        std = self.torch.exp(self.log_std).clamp(1e-3, 1.0)
        return self.torch.distributions.Normal(mean, std)

    def act(self, obs):
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1), self.critic(obs).squeeze(-1)

    def evaluate(self, obs, act):
        d = self.dist(obs)
        return d.log_prob(act).sum(-1), d.entropy().sum(-1), self.critic(obs).squeeze(-1)


def ppo_reproduce(torch, nn, args, csv_path, rows, spec, prepared, device, seed_trajs=None):
    ref_q = [q_from_row(r, spec) for r in rows]
    obs_dim = len(build_state(rows[0], spec))

    bc_states, bc_actions, _, _ = transitions_from_rows(rows, spec, "demo")
    ya_raw = torch.tensor(bc_actions, dtype=torch.float32, device=device)
    ay_mean = ya_raw.mean(0)
    ay_std = ya_raw.std(0, unbiased=False).clamp_min(1e-6)

    ac = ActorCritic(torch, nn, obs_dim, NUM_JOINTS, device, ay_mean, ay_std, args=args)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)

    # observation normalizer from demo states (fixed)
    demo_states = torch.tensor([build_state(r, spec) for r in rows], dtype=torch.float32)
    om = demo_states.mean(0).to(device)
    os = demo_states.std(0, unbiased=False).clamp_min(1e-6).to(device)
    norm = lambda v: (v - om) / os

    # offline -> online: BC-initialize the actor so PPO fine-tunes a sensible policy
    # instead of exploring a 600-step tracking task from scratch. IRPO mode folds in
    # the baseline policy's experience on the SAME demo (--seed-experience): rollouts
    # from other demos carry a different phase->pose mapping and would blur the fit.
    warm_states, warm_actions = list(bc_states), list(bc_actions)
    n_seed = 0
    for demo, traj in (seed_trajs or []):
        if demo is not None and demo != csv_path.name:
            continue
        s, a, _, _ = transitions_from_rows(traj, spec, "exp")
        warm_states.extend(s); warm_actions.extend(a)
        n_seed += 1
    if n_seed:
        print(f"    warm-start: +{n_seed} seed experience trajectories for {csv_path.name}")
    _bc_warmstart(torch, nn, ac, warm_states, warm_actions, om, os, ay_mean, ay_std,
                  device, args.bc_epochs, lr=3e-4)

    # Frozen BC reference for IRPO-style KL regularization (anchors PPO near the offline
    # policy, Eq.7; re-centered on the best rollouts during demonstration boosting).
    bc_ref = build_actor_net(args, obs_dim, NUM_JOINTS, device)
    bc_ref.load_state_dict(ac.actor.state_dict())
    for p in bc_ref.parameters():
        p.requires_grad_(False)

    env = RobotSceneEnv(args.data_root, csv_path, rows, spec, prepared, max_step_deg=args.max_step_deg)
    start_noise = math.radians(args.start_noise_deg)
    import random as _r
    rng = _r.Random(args.seed)

    def reset_full():
        start = [ref_q[0][j] + rng.gauss(0.0, start_noise) for j in range(NUM_JOINTS)]
        return env.reset(start)

    def reset_obs():
        # Reference state initialization: start training episodes at a random point of
        # the reference trajectory so PPO sees late-trajectory states immediately
        # instead of only after surviving everything before them.
        if args.no_rsi or rng.random() >= args.rsi_prob:
            return reset_full()
        t0 = rng.randrange(0, max(1, len(ref_q) - 1))
        start = [ref_q[t0][j] + rng.gauss(0.0, start_noise) for j in range(NUM_JOINTS)]
        return env.reset(start, t0=t0)

    policy = lambda row: _ppo_action(torch, ac, norm, spec, row, device)
    try:
        # main online phase
        _ppo_phase(torch, nn, args, ac, opt, env, spec, norm, reset_obs, bc_ref, device,
                   updates=args.ppo_updates, tau_start=args.reward_tau_deg,
                   tau_final=args.reward_tau_final_deg, anchor0=args.bc_reg_coef,
                   lr0=args.lr, label=args.method_name, critic_warmup=args.critic_warmup)
        # IRPO demonstration boosting: admit the best self-generated rollouts, fine-tune
        # the actor toward them, re-center the KL anchor, then keep optimizing with a
        # sharper reward. Each round is a strict continuation, so it can only tighten.
        tau = args.reward_tau_final_deg
        for k in range(args.boost_iters):
            # Boosting admits whole trajectories, so score full rollouts (no RSI here).
            best = _collect_best(torch, args, ac, norm, spec, env, reset_full, device,
                                 n=args.boost_rollouts, keep=args.boost_keep)
            bs, ba = _traj_transitions(best, spec)
            _bc_warmstart(torch, nn, ac, bs, ba, om, os, ay_mean, ay_std,
                          device, args.boost_epochs, lr=1e-4)
            bc_ref.load_state_dict(ac.actor.state_dict())
            tau = max(args.reward_tau_final_deg * 0.6, tau * 0.8)
            _ppo_phase(torch, nn, args, ac, opt, env, spec, norm, reset_obs, bc_ref, device,
                       updates=args.boost_updates, tau_start=tau, tau_final=tau,
                       anchor0=args.bc_reg_coef * 0.5, lr0=args.lr * 0.3,
                       label=f"boost{k + 1}")
    finally:
        metrics = eval_closed_loop_env(args, env, rows, spec, ref_q, policy)
        env.close()
    return metrics, policy, _policy_payload(args, spec, ac, om, os, ay_mean, ay_std, obs_dim)


def _policy_payload(args, spec, ac, om, os, ay_mean, ay_std, obs_dim):
    """Deployable checkpoint in the single-policy format scripts/simulate.py loads.

    The deterministic eval action is actor(norm_obs) * ay_std + ay_mean, which maps
    exactly onto simulate's (x - x_mean) / x_std -> model -> y * y_std + y_mean.
    """
    payload = {
        "policy_type": "ppo",
        "method": args.method_name,
        "arch": getattr(args, "arch", "mlp"),
        "input_dim": obs_dim,
        "output_dim": NUM_JOINTS,
        "activation": "tanh",
        "hidden_sizes": [256, 256],
        "model_state": {k: v.detach().cpu() for k, v in ac.actor.state_dict().items()},
        "normalizer": {
            "x_mean": om.cpu().tolist(),
            "x_std": os.cpu().tolist(),
            "y_mean": ay_mean.cpu().tolist(),
            "y_std": ay_std.cpu().tolist(),
        },
        "feature_spec": spec.to_dict(),
    }
    if payload["arch"] == "simba":
        payload["simba_hidden"] = args.simba_hidden
        payload["simba_blocks"] = args.simba_blocks
        payload["simba_expansion"] = args.simba_expansion
    return payload


def _bc_warmstart(torch, nn, ac, states, actions, om, os, ay_mean, ay_std, device, epochs, lr):
    """Supervised (BC) fit of the actor to (state -> normalized action) pairs."""
    if not states:
        return
    xs = (torch.tensor(states, dtype=torch.float32, device=device) - om) / os
    ya = (torch.tensor(actions, dtype=torch.float32, device=device) - ay_mean) / ay_std
    opt = torch.optim.AdamW(ac.actor.parameters(), lr=lr)
    mse = nn.MSELoss()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xs, ya), batch_size=256, shuffle=True)
    ac.actor.train()
    for _ in range(epochs):
        for xb, yb in loader:
            loss = mse(ac.actor(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    ac.actor.eval()


def _traj_transitions(trajs, spec):
    states, actions = [], []
    for traj in trajs:
        s, a, _, _ = transitions_from_rows(traj, spec, "boost")
        states.extend(s); actions.extend(a)
    return states, actions


def _collect_best(torch, args, ac, norm, spec, env, reset_obs, device, n, keep):
    """Roll out the deterministic policy n times; return the keep best-tracking trajectories."""
    scored = []
    for _ in range(n):
        obs_row = reset_obs()
        traj = [obs_row]
        errs = []
        done = False
        while not done:
            action = _ppo_action(torch, ac, norm, spec, obs_row, device)
            obs_row, _r, done, info = env.step(action, compute_collision=False)
            traj.append(obs_row); errs.append(info["track_err_deg"])
        if len(traj) >= 2:
            scored.append((sum(errs) / len(errs), traj))
    scored.sort(key=lambda t: t[0])
    return [traj for _e, traj in scored[:keep]]


def _ppo_phase(torch, nn, args, ac, opt, env, spec, norm, reset_obs, bc_ref, device,
               updates, tau_start, tau_final, anchor0, lr0, label, critic_warmup=0):
    """One online PPO phase: anneal reward sharpness / BC anchor / lr across `updates`."""
    total = max(1, updates)
    obs_row = reset_obs()
    for update in range(updates):
        progress = update / max(1, total - 1)
        tau = tau_start + (tau_final - tau_start) * progress
        # Anneal the BC anchor but keep a floor: with a dense, nearly-flat tracking
        # reward the late-training advantage signal is weak, and an unanchored policy
        # random-walks away from the warm-started optimum (IRPO keeps its KL
        # regularizer active throughout for the same reason).
        anchor = anchor0 * max(0.3, 1.0 - progress)
        for g in opt.param_groups:
            g["lr"] = lr0 * (1.0 - 0.9 * progress)

        obs_b, act_b, logp_b, rew_b, val_b, done_b = [], [], [], [], [], []
        for _step in range(args.rollout_steps):
            ob = norm(torch.tensor(build_state(obs_row, spec), dtype=torch.float32, device=device))
            with torch.no_grad():
                a, logp, v = ac.act(ob.unsqueeze(0))
            action = ac.raw(a.squeeze(0)).cpu().tolist()
            obs_row, _r_env, done, info = env.step(action, compute_collision=False)
            reward = math.exp(-info["track_err_deg"] / tau)
            # Early termination: a diverged episode yields no further (positive) reward,
            # so divergence is punished and samples are not wasted in useless states.
            if args.et_deg > 0 and info["track_err_deg"] > args.et_deg:
                done = True
            obs_b.append(ob); act_b.append(a.squeeze(0)); logp_b.append(logp.squeeze(0))
            rew_b.append(reward); val_b.append(v.squeeze(0)); done_b.append(float(done))
            if done:
                obs_row = reset_obs()
        with torch.no_grad():
            last_v = ac.critic(norm(torch.tensor(build_state(obs_row, spec),
                                                 dtype=torch.float32, device=device)).unsqueeze(0)).squeeze().item()
        adv, ret = compute_gae(rew_b, [v.item() for v in val_b], done_b, last_v, args.gamma, args.lam)
        ppo_update(torch, nn, ac, opt, obs_b, act_b, logp_b, adv, ret, args, device, bc_ref, anchor,
                   train_policy=(update >= critic_warmup))
        if (update + 1) % max(1, updates // 4) == 0 or update == 0:
            mean_r = sum(rew_b) / len(rew_b)
            print(f"    [{label} {update + 1:3d}/{updates}] mean_step_reward={mean_r:.3f}")


def _ppo_action(torch, ac, norm, spec, row, device):
    with torch.no_grad():
        ob = norm(torch.tensor(build_state(row, spec), dtype=torch.float32, device=device)).unsqueeze(0)
        mean = ac.actor(ob)  # deterministic at eval (normalized action space)
        raw = ac.raw(mean.squeeze(0))
    return raw.cpu().tolist()


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    adv = [0.0] * len(rewards)
    gae = 0.0
    next_v = last_value
    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
        next_v = values[t]
    ret = [adv[t] + values[t] for t in range(len(rewards))]
    return adv, ret


def ppo_update(torch, nn, ac, opt, obs_b, act_b, logp_b, adv, ret, args, device, bc_ref, anchor_coef,
               train_policy=True):
    obs = torch.stack(obs_b)
    act = torch.stack(act_b)
    old_logp = torch.stack(logp_b).detach()
    adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
    ret_t = torch.tensor(ret, dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    n = obs.shape[0]
    idx = torch.arange(n)
    for _ in range(args.ppo_epochs):
        perm = idx[torch.randperm(n)]
        approx_kls = []
        for s in range(0, n, args.minibatch):
            mb = perm[s: s + args.minibatch]
            logp, ent, v = ac.evaluate(obs[mb], act[mb])
            val_loss = ((v - ret_t[mb]) ** 2).mean()
            if train_policy:
                ratio = torch.exp(logp - old_logp[mb])
                s1 = ratio * adv_t[mb]
                s2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv_t[mb]
                pol_loss = -torch.min(s1, s2).mean()
                # IRPO-style regularization: keep the policy mean near the frozen BC policy.
                bc_reg = ((ac.actor(obs[mb]) - bc_ref(obs[mb])) ** 2).mean()
                loss = pol_loss + 0.5 * val_loss - args.entropy_coef * ent.mean() + anchor_coef * bc_reg
            else:
                loss = 0.5 * val_loss  # critic warm-up: leave the BC-initialized actor untouched
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
            opt.step()
            approx_kls.append((old_logp[mb] - logp.detach()).mean().item())
        # KL early stopping: keep the policy near the previous (and BC-init) policy
        if sum(approx_kls) / len(approx_kls) > 1.5 * args.target_kl:
            break


# ------------------------------------------------------------------- evaluation

def eval_closed_loop(args, csv_path, rows, spec, prepared, policy):
    env = RobotSceneEnv(args.data_root, csv_path, rows, spec, prepared, max_step_deg=args.max_step_deg)
    ref_q = [q_from_row(r, spec) for r in rows]
    try:
        return eval_closed_loop_env(args, env, rows, spec, ref_q, policy)
    finally:
        env.close()


def eval_closed_loop_env(args, env, rows, spec, ref_q, policy):
    obs = env.reset(ref_q[0])
    roll = [obs]
    done = False
    while not done:
        obs, _r, done, _info = env.step(policy(obs))
        roll.append(obs)
    roll_q = [q_from_row(r, spec) for r in roll]
    n = min(len(roll_q), len(ref_q))
    step_err = [_mae(roll_q[t], ref_q[t]) for t in range(n)]
    se = subtask_ends(rows)
    thr = args.reach_threshold_deg
    return {
        "track_mae": statistics.mean(step_err) if step_err else 0.0,
        "subtask_reach": (sum(1 for t in se if t < n and step_err[t] <= thr) / len(se)) if se else 0.0,
        "subtask_reach_15": (sum(1 for t in se if t < n and step_err[t] <= 15.0) / len(se)) if se else 0.0,
        "step_err_deg": [round(e, 3) for e in step_err],  # error profile for diagnostics/plots
    }


def subtask_ends(rows):
    ends = []
    for t in range(len(rows)):
        cur = (rows[t].get("current_task") or "").strip()
        nxt = (rows[t + 1].get("current_task") or "").strip() if t + 1 < len(rows) else None
        if nxt != cur:
            ends.append(t)
    return ends


def _mae(a, b):
    return sum(abs(math.degrees(x - y)) for x, y in zip(a, b)) / len(a)


def aggregate(results):
    out = {}
    for m in ("bc", "ppo"):
        ob = [r[m]["track_mae"] for r in results]
        ho = [h["track_mae"] for r in results for h in r[m].get("heldout", [])]
        ho_r5 = [h["subtask_reach"] for r in results for h in r[m].get("heldout", [])]
        out[m] = {
            "subtask_reach": statistics.mean([r[m]["subtask_reach"] for r in results]) if results else 0.0,
            "subtask_reach_15": statistics.mean([r[m]["subtask_reach_15"] for r in results]) if results else 0.0,
            "track_mae": statistics.mean(ob) if ob else 0.0,          # open-book (train == test)
            "openbook_track_maes": ob,
            "heldout_track_mae": statistics.mean(ho) if ho else 0.0,  # generalization
            "heldout_track_maes": ho,
            "heldout_subtask_reach": statistics.mean(ho_r5) if ho_r5 else 0.0,
        }
    return out


if __name__ == "__main__":
    main()
