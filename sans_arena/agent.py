"""The policy network, and loading it from a checkpoint."""
import torch
import torch.nn as nn

from .btsim.sim import N_ACTIONS


class RunningNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, tot = bm - self.mean, self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10, 10)


def mlp(i, o, hidden, out_gain):
    layers, d = [], i
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, 2 ** 0.5)
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.ReLU()]
        d = h
    out = nn.Linear(d, o)
    nn.init.orthogonal_(out.weight, out_gain)
    nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class Agent(nn.Module):
    def __init__(self, obs_dim, hidden=(512, 512, 256), n_actions=N_ACTIONS):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, n_actions, hidden, 0.01)
        self.critic = mlp(obs_dim, 1, hidden, 1.0)

    def logits(self, obs):
        return self.actor(self.norm(obs))

    def act(self, obs, greedy=False):
        logits = self.logits(obs)
        if greedy:
            return logits.argmax(-1)
        return torch.distributions.Categorical(logits=logits).sample()

    def evaluate(self, obs, action=None):
        x = self.norm(obs)
        dist = torch.distributions.Categorical(logits=self.actor(x))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x).squeeze(-1)


def load_agent(ckpt):
    """Returns (agent on the CPU, number of nearest objects it observes)."""
    blob = torch.load(ckpt, map_location="cpu", weights_only=True)
    a = blob["args"]
    agent = Agent(blob["obs_dim"], tuple(a.get("hidden", (512, 512, 256))))
    agent.load_state_dict(blob["agent"])
    agent.eval()
    return agent, a.get("k_near", 24)
