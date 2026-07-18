"""
open pit dispatch env. one shovel picks per free truck.
time is discrete, one step is roughly a minute.

this got messy, sorry future me. the state vector is just everything
concatenated. it works but a dict space would've been cleaner.
"""

import numpy as np


# truck states
QUEUE, LOAD, HAUL, DUMP, RETURN = range(5)


class MineEnv:
    def __init__(self, n_trucks=12, n_shovels=3, seed=0, breakdown_rate=0.002):
        self.n_trucks = n_trucks
        self.n_shovels = n_shovels
        self.breakdown_rate = breakdown_rate
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.t = 0
        # every truck starts free and queuing at shovel 0
        self.truck_state = np.full(self.n_trucks, QUEUE)
        self.truck_timer = np.zeros(self.n_trucks, dtype=int)
        self.truck_shovel = np.zeros(self.n_trucks, dtype=int)
        self.shovel_up = np.ones(self.n_shovels, dtype=bool)
        self.shovel_down_for = np.zeros(self.n_shovels, dtype=int)
        self.moved = 0.0
        return self._obs()

    def _queues(self):
        q = np.zeros(self.n_shovels, dtype=int)
        for i in range(self.n_trucks):
            if self.truck_state[i] == QUEUE:
                q[self.truck_shovel[i]] += 1
        return q

    def _obs(self):
        # flatten everything. not proud of it.
        q = self._queues()
        parts = [
            self.truck_state / 4.0,
            self.truck_timer / 30.0,
            self.truck_shovel / max(1, self.n_shovels - 1),
            q / self.n_trucks,
            self.shovel_up.astype(float),
        ]
        return np.concatenate(parts).astype(np.float32)

    def free_trucks(self):
        # a truck needs a decision when it's queuing with timer 0
        return [i for i in range(self.n_trucks)
                if self.truck_state[i] == QUEUE and self.truck_timer[i] == 0]

    def step(self, actions):
        """
        actions: dict {truck_idx: shovel_idx} for the free trucks.
        anything not assigned just keeps waiting.
        """
        for truck, shovel in actions.items():
            self.truck_shovel[truck] = shovel

        self._advance_shovels()
        reward = self._advance_trucks()

        self.t += 1
        done = self.t >= 600  # one shift-ish
        return self._obs(), reward, done, {}

    def _advance_shovels(self):
        for s in range(self.n_shovels):
            if self.shovel_up[s]:
                if self.rng.random() < self.breakdown_rate:
                    self.shovel_up[s] = False
                    self.shovel_down_for[s] = self.rng.integers(20, 60)
            else:
                self.shovel_down_for[s] -= 1
                if self.shovel_down_for[s] <= 0:
                    self.shovel_up[s] = True

    def _advance_trucks(self):
        reward = 0.0
        # figure out which truck is at the head of each shovel queue
        heads = {}
        for s in range(self.n_shovels):
            waiting = [i for i in range(self.n_trucks)
                       if self.truck_state[i] == QUEUE and self.truck_shovel[i] == s]
            if waiting and self.shovel_up[s]:
                heads[s] = waiting[0]

        for i in range(self.n_trucks):
            st = self.truck_state[i]
            if st == QUEUE:
                if heads.get(self.truck_shovel[i]) == i:
                    self.truck_state[i] = LOAD
                    self.truck_timer[i] = self.rng.integers(3, 8)  # variable load
                else:
                    reward -= 0.01  # small waiting penalty
            elif self.truck_timer[i] > 0:
                self.truck_timer[i] -= 1
                if self.truck_timer[i] == 0:
                    reward += self._transition(i)
        return reward

    def _transition(self, i):
        st = self.truck_state[i]
        if st == LOAD:
            self.truck_state[i] = HAUL
            self.truck_timer[i] = self.rng.integers(8, 14)
        elif st == HAUL:
            self.truck_state[i] = DUMP
            self.truck_timer[i] = 2
        elif st == DUMP:
            self.truck_state[i] = RETURN
            self.truck_timer[i] = self.rng.integers(6, 12)
            self.moved += 1
            return 1.0  # one load delivered
        elif st == RETURN:
            self.truck_state[i] = QUEUE
            self.truck_timer[i] = 0
        return 0.0
