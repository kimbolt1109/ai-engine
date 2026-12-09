"""PPO in the style of CleanRL's `ppo_continuous_action.py`, on the engine's
Gymnasium vector environment.

What it shows about the engine's vector API:

- `terminated` and `truncated` are separate, so a time-limit truncation is
  bootstrapped from the value of the state the episode ended on instead of being
  treated as a true end (the bug a merged "done" flag causes).
- The autoreset mode is SAME_STEP: the observation `step()` returns already
  belongs to the new episode, and `info["final_obs"][i]` is the observation the
  old one ended on (where `info["_final_obs"][i]` is True).

Install (the engine's shared library must be built first):

    cargo build --release -p engine-ffi
    pip install -e "python[examples]"          # gymnasium + torch

Smoke run (a few thousand environment steps, well under a minute):

    python examples/ppo_cleanrl_style.py --total-timesteps 4096 --num-envs 8 \
        --num-steps 128 --max-episode-ticks 120

It is a reference for the API, not a tuned agent: the arena task needs far more
steps than the default budget to learn. The loop was smoke-run, not trained to a
score.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.distributions.normal import Normal  # noqa: E402

import ai_engine  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-type", default="physics_arena_3d", choices=("physics_arena_3d", "multi_agent_forage"))
    parser.add_argument("--max-episode-ticks", type=int, default=None, help="shorten episodes (config override)")
    parser.add_argument("--total-timesteps", type=int, default=4096, help="environment steps budget (small by default)")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=128, help="rollout length per environment")
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, action_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = self.actor_mean(obs)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.critic(obs)


def main() -> None:
    args = parse_args()
    batch_size = args.num_envs * args.num_steps
    minibatch_size = batch_size // args.num_minibatches
    num_updates = max(1, args.total_timesteps // batch_size)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = None if args.max_episode_ticks is None else {"max_episode_ticks": args.max_episode_ticks}
    envs = ai_engine.make_vec(args.env_type, num_envs=args.num_envs, seed=args.seed, config=config)
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    action_dim = int(np.prod(envs.single_action_space.shape))
    low = torch.as_tensor(envs.single_action_space.low)
    high = torch.as_tensor(envs.single_action_space.high)

    agent = Agent(obs_dim, action_dim)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    obs = torch.zeros((args.num_steps, args.num_envs, obs_dim))
    actions = torch.zeros((args.num_steps, args.num_envs, action_dim))
    logprobs = torch.zeros((args.num_steps, args.num_envs))
    rewards = torch.zeros((args.num_steps, args.num_envs))
    ends = torch.zeros((args.num_steps, args.num_envs))  # 1 when this step ended the episode
    values = torch.zeros((args.num_steps, args.num_envs))

    next_obs_np, _ = envs.reset(seed=args.seed)
    next_obs = torch.as_tensor(next_obs_np)
    episode_return = np.zeros(args.num_envs, dtype=np.float64)
    finished_returns: list[float] = []
    truncated_bootstraps = 0
    start = time.time()
    global_step = 0

    for update in range(1, num_updates + 1):
        for step in range(args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
            values[step] = value.flatten()
            actions[step], logprobs[step] = action, logprob

            env_action = torch.max(torch.min(action, high), low).numpy()
            next_obs_np, reward, terminated, truncated, info = envs.step(env_action)
            step_reward = torch.as_tensor(reward, dtype=torch.float32)

            # A time-limit truncation is not a true end of the task: bootstrap from
            # the value of the state the episode ended on (final_obs), not from the
            # first observation of the next episode.
            only_truncated = truncated & ~terminated
            if only_truncated.any():
                index = np.flatnonzero(only_truncated)
                final = torch.as_tensor(np.stack([info["final_obs"][i] for i in index]))
                with torch.no_grad():
                    step_reward[index] += args.gamma * agent.get_value(final).flatten()
                truncated_bootstraps += len(index)

            rewards[step] = step_reward
            done = terminated | truncated
            ends[step] = torch.as_tensor(done, dtype=torch.float32)
            next_obs = torch.as_tensor(next_obs_np)

            episode_return += reward
            for i in np.flatnonzero(done):
                finished_returns.append(float(episode_return[i]))
                episode_return[i] = 0.0

        # Generalized advantage estimation. `ends[t]` says the step at t ended the
        # episode, so nothing flows back across it (SAME_STEP autoreset).
        with torch.no_grad():
            next_value = agent.get_value(next_obs).flatten()
            advantages = torch.zeros_like(rewards)
            last_gae = torch.zeros(args.num_envs)
            for t in reversed(range(args.num_steps)):
                following = next_value if t == args.num_steps - 1 else values[t + 1]
                not_ended = 1.0 - ends[t]
                delta = rewards[t] + args.gamma * following * not_ended - values[t]
                last_gae = delta + args.gamma * args.gae_lambda * not_ended * last_gae
                advantages[t] = last_gae
            returns = advantages + values

        b_obs = obs.reshape(-1, obs_dim)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape(-1, action_dim)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        indices = np.arange(batch_size)
        for _ in range(args.update_epochs):
            np.random.shuffle(indices)
            for begin in range(0, batch_size, minibatch_size):
                mb = indices[begin : begin + minibatch_size]
                _, new_logprob, entropy, new_value = agent.get_action_and_value(b_obs[mb], b_actions[mb])
                ratio = (new_logprob - b_logprobs[mb]).exp()
                mb_adv = b_advantages[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                policy_loss = torch.max(
                    -mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                ).mean()
                new_value = new_value.view(-1)
                value_loss = 0.5 * ((new_value - b_returns[mb]) ** 2).mean()
                loss = policy_loss - args.ent_coef * entropy.mean() + args.vf_coef * value_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        recent = finished_returns[-20:]
        print(
            f"update {update}/{num_updates} step {global_step} "
            f"sps {int(global_step / (time.time() - start))} "
            f"episodes {len(finished_returns)} "
            f"mean_return {np.mean(recent) if recent else float('nan'):.3f} "
            f"value_loss {value_loss.item():.4f} policy_loss {policy_loss.item():.4f} "
            f"truncation_bootstraps {truncated_bootstraps}"
        )
    envs.close()
    print(f"done: {global_step} environment steps in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
