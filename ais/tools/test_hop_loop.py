#!/usr/bin/env python3
"""Offline check of the runner's hop loop (--hop_ticks K) with the robot and sensor replaced by the simulator.

  cd ~/projects/2D_Haptic_Search && ~/miniconda3/envs/suctionRL/bin/python ~/ros2_ws/src/suction_cup/ais/tools/test_hop_loop.py [K] [controllers]
Uses the fakes of test_runner_loop.py. Each hop steps the simulator along the K per-tick targets (as if the cup slid,
which is what the paper session's replay does); readings are the simulator pressures at the end of the hop.
With no pressure stop, the first hop at whose end the simulator reports the geometric seal is compared, case by case,
with a reference that steps the standard simulator (FinalEnvV2.step, its own observation) and decides only every K ticks
(the rule of docs/handoff/hopping_20261210/hopsim.py). The paper session's rows_hop.json (variant base) is printed too;
its environment differs slightly from FinalEnvV2 even at K = 1, so it is not an exact reference.
"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_runner_loop as T  # noqa: E402  (loads the runner with time.sleep disabled)

runner, rf = T.runner, T.rf


def fake_read(io, cup, wait_s, window_s=None):
    return cup.sim_vacuum(io.pressure()), np.zeros(1), None


def fake_move(rtde, args, plan, targets):
    for t in targets:
        rtde.servoL(t, 0.0, 0.0, 1.0 / runner.CONTROL_HZ, 0.1, 300.)
    if rtde.env.state['success'] and rtde.first_seal is not None and getattr(rtde, 'hop_seal', None) is None:
        rtde.hop_seal = rtde.env.sim.tick


runner.hop_read, runner.hop_move = fake_read, fake_move


def run(spec):
    ch, controller, seed, K = spec
    import csv
    from shapely.geometry import shape
    from tools.evaluate_v2_final import FinalEnvV2, final_inputs
    from tools.fixture_calibration import Calibration, solve
    from tools.train_continuous_rl import case_noise_seed
    rng = np.random.default_rng(seed)
    lay = json.loads(Path('robot/fixture_final_subset_K10/fixture_layout.json').read_text())
    th = np.radians(rng.uniform(-180, 180)); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = rng.uniform(300, 700, 2)
    pts = {n: tuple(np.r_[R @ np.array(p) + t, 20.0 - lay['calibration']['bore_depth']] / 1000)
           for n, p in lay['calibration']['bores'].items()}
    cal = Calibration(solve(pts), lay)
    cup = rf.CupConfig('fake', dict(chambers=ch, tcp_offset=[0] * 6, chamber_map=[int(i) for i in rng.permutation(ch)],
                                     body_offset_deg=float(rng.uniform(-180, 180)), calibrated=True))
    args = Namespace(press_mm=5.0, settle_s=0.0, seal_frac=2.0, pmax_kpa=64.4, lookahead=0.1, gain=300., q6_home_deg=0.,
                     hop_ticks=K, hop_mode='hop', hop_wait_s=0.0, hop_clear_mm=2.0, hop_press_speed=0.01)
    rows = [r for r in csv.DictReader(open('robot/fixture_final_subset_K10/trial_schedule.csv'))
            if int(r['chambers']) == ch and r['controller'] == controller]
    cases = {c['id']: c for c in final_inputs()[1]}
    out = []
    for row in rows:
        c = cases[row['case_id']]
        row = dict(row, start_x_object=repr(c['center'][0]), start_y_object=repr(c['center'][1]), start_yaw_deg=repr(c['yaw']))
        env = FinalEnvV2(chambers=ch, variant='mlp_h5s5_log', pressure_model='v2', shaping='log')
        env.objects = dict(env.objects)
        poly = json.loads((Path('data/robot_as_built_K10/objects') / f"{c['object_id']}.json").read_text())['polygon']
        env.objects[c['object']] = (shape(poly), env.objects[c['object']][1])
        env.reset(options=dict(case=c, noise_seed=case_noise_seed(c['id']), model_params={}))
        plan = runner.Plan(row, cal, cup)
        ur = T.FakeUR(env, cal, cup); ur.obj = row['object']; ur.hop_seal = None
        if env.state['success']:
            ur.first_seal = ur.hop_seal = 0
        ctrl, _ = runner.controller_for(row, cup, T.PACKAGE / 'policies')
        ur.pose = rf.tool_pose([plan.xy[0], plan.xy[1], plan.z_top + 0.05], plan.psi)
        summary, arrays = runner.run_trial(args, cup, plan, ur, T.FakeIO(env, cup), ctrl)
        out.append(dict(case_id=row['case_id'], hop_seal=ur.hop_seal, reason=summary['reason'], hops=summary['hops']))
    return spec, out


def reference(spec):
    """Standard simulator, command decided every K ticks and held; seal counted only at the end of a hold."""
    ch, controller, _, K = spec
    import torch
    torch.set_num_threads(1)
    from shapely.geometry import shape
    from stable_baselines3 import PPO
    from haptic_search.continuous.controllers import ContinuousHeuristic
    from tools.evaluate_v2_final import FinalEnvV2, final_inputs
    from tools.train_continuous_rl import case_noise_seed
    objects = json.loads(Path('robot/fixture_final_subset_K10/robot_subset_K10.json').read_text())['objects']
    sd = json.loads(Path('outputs/v3_deveval_20261109/robot_seeds.json').read_text())
    model = PPO.load(f"outputs/v3_train_20261109/runs/{sd[f'ppo_ch{ch}']['run']}/final.zip", device='cpu') if controller == 'ppo' else None
    out = {}
    for c in [c for c in final_inputs()[1] if c['object_id'] in objects]:
        env = FinalEnvV2(chambers=ch, variant='mlp_h5s5_log', pressure_model='v2', shaping='log')
        env.objects = dict(env.objects)
        poly = json.loads((Path('data/robot_as_built_K10/objects') / f"{c['object_id']}.json").read_text())['polygon']
        env.objects[c['object']] = (shape(poly), env.objects[c['object']][1])
        o, _ = env.reset(options=dict(case=c, noise_seed=case_noise_seed(c['id']), model_params={}))
        h = ContinuousHeuristic(controller, ch, 10., 10., .5) if model is None else None
        seal, k = (0 if env.state['success'] else None), 0
        while seal is None and k < 500:
            if k % K == 0:
                if h:
                    v, w = h.command(env.state['pressures_pa'], env.state['yaw_deg'], K / env.hz)
                    a = np.deg2rad(env.state['yaw_deg']); cc, ss = np.cos(a), np.sin(a)
                    act = np.r_[np.array([[cc, ss], [-ss, cc]]) @ v / env.speed, w / env.yaw_rate]
                else:
                    act, _ = model.predict(o, deterministic=True)
            o, r, te, tr, info = env.step(act); env.finished = False; k += 1
            if te and k % K == 0:
                seal = k
            if np.hypot(env.state['x_mm'], env.state['y_mm']) > 30.:
                break
        out[c['id']] = seal
    return spec, out


def main():
    from concurrent.futures import ProcessPoolExecutor
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    ref = {(r['controller'], r['chambers'], r['case_id']): r for r in json.loads(
        Path('docs/handoff/hopping_20261210/rows_hop.json').read_text()) if r['variant'] == 'base' and r['hold'] == K}
    ctrls = sys.argv[2].split(',') if len(sys.argv) > 2 else ('greedy', 'yaw_momentum', 'ppo')
    specs = [(ch, c, 10 * ch + k, K) for ch in (3, 6) for k, c in enumerate(ctrls)]
    with ProcessPoolExecutor(max_workers=2 * len(specs)) as pool:
        refs = dict(pool.map(reference, specs))
        for spec, out in pool.map(run, specs):
            ch, controller = spec[:2]
            mine = {o['case_id']: (o['hop_seal'] if o['hop_seal'] is not None and o['hop_seal'] <= 500 else None) for o in out}
            std = refs[spec]
            same = sum(mine[c] == std[c] for c in mine)
            st = [ref[(controller, ch, c)] for c in mine]
            print(f'{ch}ch {controller:13s} K={K}: runner hop loop {sum(v is not None for v in mine.values()):3d}  '
                  f'standard-simulator reference {sum(v is not None for v in std.values()):3d}  same outcome and tick {same}/100  '
                  f'(paper replay {sum(s["success"] for s in st)})', flush=True)
            for c in mine:
                if mine[c] != std[c]:
                    print(f'    differs: {c}  runner {mine[c]}  reference {std[c]} (ticks; None = not sealed)')


if __name__ == '__main__':
    main()
