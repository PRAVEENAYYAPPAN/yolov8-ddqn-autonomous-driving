"""
Train DDQN Decision-Making Agent
==================================
Trains the DDQN agent in the simulated DrivingEnvironment,
producing the Table 2 metrics from the paper.

Usage
-----
    python scripts/train_ddqn.py --config configs/config.yaml
    python scripts/train_ddqn.py --config configs/config.yaml --episodes 5000
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
import numpy as np

from src.perception.state_encoder import StateEncoder
from src.decision.ddqn_agent import DDQNAgent
from src.decision.reward_function import RewardFunction, ACTION_NAMES
from src.environment.driving_env import DrivingEnvironment
from utils.metrics import DDQNMetrics


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate_agent(
    agent: DDQNAgent,
    env: DrivingEnvironment,
    n_episodes: int = 10,
) -> dict:
    """Run n_episodes in eval mode (ε=0) and return mean stats."""
    rewards, lengths, collisions = [], [], []
    for _ in range(n_episodes):
        state = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action = agent.select_action(state, eval_mode=True)
            state, reward, done, info = env.step(action)
            ep_reward += reward
        rewards.append(ep_reward)
        lengths.append(info["steps"])
        collisions.append(int(info["collision"]))
    return {
        "mean_reward":    float(np.mean(rewards)),
        "std_reward":     float(np.std(rewards)),
        "mean_length":    float(np.mean(lengths)),
        "collision_rate": float(np.mean(collisions)),
    }


def print_progress_table(episode: int, avg_score: float, epsilon: float, memory_size: int) -> None:
    """Replicates Table 2 row printing from the paper."""
    print(f"  Ep {episode:>6,} | Avg Score: {avg_score:>7.2f} | ε: {epsilon:.4f} | Memory: {memory_size:>7,}")


def train(cfg: dict, total_episodes: int) -> None:
    dc  = cfg["ddqn"]
    ec  = cfg["environment"]

    # ── Build components ──────────────────────────────────────────────────────
    encoder    = StateEncoder.from_config(cfg)
    reward_fn  = RewardFunction.from_config(cfg)
    env        = DrivingEnvironment.from_config(cfg, encoder, reward_fn)
    agent      = DDQNAgent.from_config(cfg)
    metrics    = DDQNMetrics(window=100)

    models_dir = Path(cfg["paths"]["models_dir"])
    logs_dir   = Path(cfg["paths"]["logs_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    best_ddqn  = cfg["paths"]["best_ddqn_model"]
    metrics_json = str(logs_dir / "ddqn_metrics.json")
    metrics_plot = str(logs_dir / "ddqn_training.png")

    print(f"\n{'='*65}")
    print(f"  DDQN Training — {total_episodes:,} episodes")
    print(f"  State dim: {ec['state_dim']} | Actions: {ec['num_actions']}")
    print(f"  Batch: {dc['batch_size']} | γ={dc['gamma']} | ε decay={dc['epsilon_decay']}")
    print(f"{'='*65}\n")

    # ── Print Table 2 header ──────────────────────────────────────────────────
    print(f"  {'Episode':>8} | {'Avg Score':>10} | {'Epsilon':>8} | {'Memory':>9}")
    print(f"  {'-'*55}")

    t_start    = time.time()
    ep_loss    = 0.0
    ep_loss_n  = 0

    for episode in range(1, total_episodes + 1):
        state   = env.reset()
        ep_reward = 0.0
        ep_steps  = 0
        collision = False
        done      = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.store(state, action, reward, next_state, done)

            loss = agent.update()
            if loss is not None:
                ep_loss   += loss
                ep_loss_n += 1

            state      = next_state
            ep_reward += reward
            ep_steps  += 1
            collision  = info["collision"]

        agent.decay_epsilon()

        avg_loss = ep_loss / max(ep_loss_n, 1)
        avg_reward = metrics.record(
            episode=episode,
            reward=ep_reward,
            epsilon=agent.epsilon,
            loss=avg_loss if ep_loss_n > 0 else None,
            length=ep_steps,
            collision=collision,
        )
        ep_loss = ep_loss_n = 0

        # ── Logging ───────────────────────────────────────────────────────────
        log_interval  = dc.get("log_interval", 100)
        save_interval = dc.get("save_interval", 500)
        eval_interval = dc.get("eval_interval", 250)

        if episode % log_interval == 0:
            elapsed = time.time() - t_start
            print_progress_table(episode, avg_reward, agent.epsilon, len(agent.memory))
            print(f"          Loss: {avg_loss:.4f} | Elapsed: {elapsed/60:.1f}m")

        if episode % save_interval == 0:
            ckpt_path = str(models_dir / f"ddqn_ep{episode}.pth")
            agent.save(ckpt_path)
            metrics.save(metrics_json)
            metrics.plot(metrics_plot)

        if episode % eval_interval == 0:
            eval_stats = evaluate_agent(agent, env, n_episodes=dc.get("eval_episodes", 10))
            print(f"\n  [Eval @ {episode:,}] "
                  f"mean_reward={eval_stats['mean_reward']:.2f} "
                  f"collision_rate={eval_stats['collision_rate']*100:.1f}%\n")
            if eval_stats["mean_reward"] >= metrics.best_avg_reward:
                agent.save(best_ddqn)
                print(f"  ★ New best model saved → {best_ddqn}")

    # ── Final save ────────────────────────────────────────────────────────────
    agent.save(best_ddqn)
    metrics.save(metrics_json)
    metrics.plot(metrics_plot)

    total_time = time.time() - t_start
    final_eval = evaluate_agent(agent, env, n_episodes=50)

    print(f"\n{'='*65}")
    print(f"  Training Complete in {total_time/60:.1f} minutes")
    print(f"  Final Evaluation (50 eps):")
    print(f"    Mean reward    : {final_eval['mean_reward']:.2f} ± {final_eval['std_reward']:.2f}")
    print(f"    Collision rate : {final_eval['collision_rate']*100:.1f}%")
    print(f"    Mean ep length : {final_eval['mean_length']:.1f} steps")
    print(f"  Best DDQN model → {best_ddqn}")
    print(f"  Metrics plot    → {metrics_plot}")
    print(f"{'='*65}\n")


def main():
    parser = argparse.ArgumentParser(description="Train DDQN Decision Agent")
    parser.add_argument("--config",   type=str,  default="configs/config.yaml")
    parser.add_argument("--episodes", type=int,  default=None,
                        help="Override episode count from config")
    parser.add_argument("--resume",   type=str,  default=None,
                        help="Resume from checkpoint path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    total_ep = args.episodes or cfg["ddqn"]["episodes"]

    print(f"[DDQN Training]")
    print(f"  Config   : {args.config}")
    print(f"  Episodes : {total_ep:,}")
    print(f"  Device   : {cfg['ddqn']['device']}")

    train(cfg, total_ep)


if __name__ == "__main__":
    main()
