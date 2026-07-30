# haul-truck-rl

An open pit mine dispatching problem, framed as an RL environment. You've got a handful of shovels loading trucks, the trucks haul to a dump or a crusher and come back. Question is which shovel do you send each truck to so the whole fleet moves the most material, when loading times vary and things break down.

Most real dispatch systems use fixed rules or a solver that re-optimises every few minutes. I wanted to see how far a learned policy gets, mostly because I think the interesting bit is handling the uncertainty (a shovel going down, a truck being slow) without re-solving from scratch every time.

Very much a research sandbox, not production anything.

## the environment

`env/mine.py` is a gym style env. Discrete time steps. State is roughly:

- where each truck is (queuing, loading, hauling, dumping, returning) and time left in that state
- queue length at each shovel
- which shovels are up
- rough position of trucks in transit

Action: when a truck becomes free, pick a shovel for it. Reward is tonnes moved per step minus a small penalty for queue waiting.

It's a bit hacky. The state encoding especially, I flattened everything into one vector and it's probably too big. Works though.

## agents

- `agents/greedy.py` shortest queue heuristic, this is the baseline everyone actually uses
- `agents/dqn.py` a DQN, beats greedy on the medium map, loses on the big one (why? still figuring out)
- ppo, started it, not committed yet

## running

```
python -m agents.greedy       # baseline
python train.py --agent dqn   # trains, dumps a plot to runs/
```

## where I'm up to

greedy is a genuinely strong baseline, that surprised me a bit. dqn edges it on throughput but only after a lot of episodes and it's fragile to the reward shaping. suspect the win is mostly in the breakdown handling, greedy keeps sending trucks to a queue behind a slow shovel.

## evaluating it

`agents/evaluate.py` + `notebooks/rl_eval.ipynb`. runs each policy over 50 seeds so it's a distribution not one lucky episode, on a healthy fleet and a stressed one (shovels break 3x as often).

short version of what came out: on a healthy fleet dqn and greedy basically overlap, shortest-queue is hard to beat when nothing's going wrong. dqn only pulls ahead on the stressed fleet, greedy keeps feeding trucks behind a downed shovel and drops harder. so the honest headline is "RL helps under disruption and does nothing for you otherwise", not "RL beats the baseline". worth knowing before you'd put it near a real operation.

## todo / thoughts

- the breakdown model is too simple, poisson with a fixed rate. real failures cluster
- reward shaping is doing too much work, want to get throughput up with a sparser reward
- multi agent framing might be cleaner, one policy per truck sharing weights
- read the Alarie & Gamache dispatching survey again, half of this is a solved OR problem and I keep forgetting that
- honestly the sim is the hard part not the RL
