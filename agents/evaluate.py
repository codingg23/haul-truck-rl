"""
compare policies properly instead of eyeballing one episode.

run each policy over many seeds so we're looking at a distribution of throughput,
not a lucky run. then a stress version with a higher breakdown rate, because the
whole pitch for the learned policy is that it handles a shovel going down better
than shortest-queue does. want to actually check that rather than assume it.
"""

import numpy as np

from env.mine import MineEnv
from agents.greedy import greedy_action


def run_policy(pick_action, seeds=50, **env_kw):
    """pick_action(env) -> dict of {truck: shovel}. returns loads per shift per seed."""
    out = []
    for s in range(seeds):
        env = MineEnv(seed=s, **env_kw)
        env.reset()
        done = False
        while not done:
            _, _, done, _ = env.step(pick_action(env))
        out.append(env.moved)
    return np.array(out)


def dqn_policy(agent):
    # wrap a trained agent as a greedy (eps=0) action picker
    def pick(env):
        actions = {}
        obs = env._obs()
        for truck in env.free_trucks():
            actions[truck] = agent.act(obs, env.shovel_up)
        return actions
    return pick


def compare(agent=None, seeds=50):
    rows = {}
    for label, rate in [("healthy", 0.002), ("stressed", 0.006)]:
        g = run_policy(greedy_action, seeds=seeds, breakdown_rate=rate)
        rows[(label, "greedy")] = g
        if agent is not None:
            old_eps = agent.eps
            agent.eps = 0.0  # act greedily wrt the learned Q
            d = run_policy(dqn_policy(agent), seeds=seeds, breakdown_rate=rate)
            agent.eps = old_eps
            rows[(label, "dqn")] = d

    for (label, name), arr in rows.items():
        print(f"{label:9s} {name:6s}  {arr.mean():6.1f} +/- {arr.std():4.1f}  loads/shift")

    # the interesting number: how much does each policy drop when shovels fail more
    for name in ("greedy", "dqn"):
        if ("healthy", name) in rows:
            drop = 1 - rows[("stressed", name)].mean() / rows[("healthy", name)].mean()
            print(f"{name} throughput drop under stress: {drop:.1%}")

    return rows


if __name__ == "__main__":
    # greedy only if you just want the baseline distribution
    compare(agent=None)
