"""
DQN over the flattened state. one shared net picks a shovel for each free
truck independently, which isn't really correct (the trucks affect each other)
but it trains and it works ok. proper multi agent version is on the todo list.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random


class QNet(nn.Module):
    def __init__(self, obs_dim, n_shovels, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_shovels),
        )

    def forward(self, x):
        return self.net(x)


class Replay:
    def __init__(self, cap=50000):
        self.buf = deque(maxlen=cap)

    def push(self, *xs):
        self.buf.append(xs)

    def sample(self, n):
        batch = random.sample(self.buf, n)
        return map(np.array, zip(*batch))

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    def __init__(self, obs_dim, n_shovels, lr=1e-3, gamma=0.99):
        self.q = QNet(obs_dim, n_shovels)
        self.tgt = QNet(obs_dim, n_shovels)
        self.tgt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma = gamma
        self.n_shovels = n_shovels
        self.eps = 1.0

    def act(self, obs, up_mask):
        # eps greedy, but never pick a downed shovel
        if random.random() < self.eps:
            options = [s for s in range(self.n_shovels) if up_mask[s]]
            return random.choice(options) if options else 0
        with torch.no_grad():
            qv = self.q(torch.tensor(obs)).numpy()
        qv[~up_mask] = -1e9
        return int(qv.argmax())

    def learn(self, replay, batch=64):
        if len(replay) < batch:
            return
        s, a, r, s2, d = replay.sample(batch)
        s = torch.tensor(s, dtype=torch.float32)
        s2 = torch.tensor(s2, dtype=torch.float32)
        a = torch.tensor(a, dtype=torch.long)
        r = torch.tensor(r, dtype=torch.float32)
        d = torch.tensor(d, dtype=torch.float32)

        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            tgt = r + self.gamma * self.tgt(s2).max(1).values * (1 - d)
        loss = F.mse_loss(q, tgt)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return loss.item()

    def sync(self):
        self.tgt.load_state_dict(self.q.state_dict())
