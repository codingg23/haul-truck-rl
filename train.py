import argparse
import numpy as np

from env.mine import MineEnv
from agents.dqn import DQNAgent, Replay


def train_dqn(episodes=400):
    env = MineEnv(seed=0)
    obs = env.reset()
    agent = DQNAgent(obs_dim=len(obs), n_shovels=env.n_shovels)
    replay = Replay()

    history = []
    for ep in range(episodes):
        obs = env.reset()
        done = False
        while not done:
            free = env.free_trucks()
            actions = {}
            for truck in free:
                a = agent.act(obs, env.shovel_up)
                actions[truck] = a
            obs2, r, done, _ = env.step(actions)
            # store one transition per free truck, all share the reward. rough.
            for truck, a in actions.items():
                replay.push(obs, a, r, obs2, float(done))
            agent.learn(replay)
            obs = obs2

        agent.eps = max(0.05, agent.eps * 0.99)
        if ep % 10 == 0:
            agent.sync()
        history.append(env.moved)
        if ep % 20 == 0:
            print(f"ep {ep:4d}  moved={env.moved:.0f}  eps={agent.eps:.2f}")

    # meant to save a plot to runs/ here, matplotlib import kept crashing on
    # the box, left it for now
    return history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="dqn")
    args = p.parse_args()
    if args.agent == "dqn":
        train_dqn()
    else:
        raise SystemExit(f"unknown agent {args.agent}")
