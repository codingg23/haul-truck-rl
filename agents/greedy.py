"""
shortest queue baseline. send each free truck to the up shovel with the
fewest trucks waiting. dead simple and annoyingly hard to beat.
"""

import numpy as np

from env.mine import MineEnv, QUEUE


def greedy_action(env):
    q = env._queues()
    actions = {}
    for truck in env.free_trucks():
        # only consider shovels that are up
        options = [s for s in range(env.n_shovels) if env.shovel_up[s]]
        if not options:
            continue
        best = min(options, key=lambda s: q[s])
        actions[truck] = best
        q[best] += 1  # pretend we queued it so the next truck spreads out
    return actions


def run(episodes=20):
    totals = []
    for ep in range(episodes):
        env = MineEnv(seed=ep)
        obs = env.reset()
        done = False
        while not done:
            obs, r, done, _ = env.step(greedy_action(env))
        totals.append(env.moved)
    print(f"greedy: {np.mean(totals):.1f} loads/shift (+/- {np.std(totals):.1f})")


if __name__ == "__main__":
    run()
