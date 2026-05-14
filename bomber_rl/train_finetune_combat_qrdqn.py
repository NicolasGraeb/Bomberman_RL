import argparse

import torch
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import get_linear_fn, get_schedule_fn

from sb3_contrib import QRDQN

from bomber_rl.bomber_parallel_env import BombermanParallelEnv
from bomber_rl.env_utils import make_vec_env


def apply_combat_reward_profile(step_penalty: float, draw_penalty: float) -> None:
    """
    Combat finetune: drop coin/farming incentives, keep and boost fight shaping.
    """
    BombermanParallelEnv.COIN_REWARD = 0.0
    BombermanParallelEnv.BOMB_NEAR_ENEMY_ESCAPE_REWARD = 2.0
    BombermanParallelEnv.MOVE_REWARD = 0.01

    BombermanParallelEnv.BOMB_LEGAL_PLACE_REWARD = 0.3
    BombermanParallelEnv.BOMB_THREATENS_ENEMY_REWARD = 6.0
    BombermanParallelEnv.BOMB_NEAR_ENEMY_PLACE_REWARD = 3.0
    BombermanParallelEnv.CORNER_BOMB_REWARD = 16.0
    BombermanParallelEnv.UNSAFE_BOMB_PENALTY = 16.0
    BombermanParallelEnv.PURSUIT_REWARD = 0.06
    BombermanParallelEnv.RETREAT_PENALTY = 0.03

    BombermanParallelEnv.DRAW_PENALTY = draw_penalty
    # Base per-step reward is created in step(); this maps to that line.
    # Keep a tiny negative reward so the agent is pushed to force engagements.
    BombermanParallelEnv.REWARD_SCALE = 1.0
    BombermanParallelEnv._COMBAT_STEP_PENALTY = step_penalty


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", type=str, required=True, help="Path to pretrained QRDQN model (.zip)")
    parser.add_argument("--timesteps", type=int, default=6_000_000)
    parser.add_argument("--save", type=str, default="qrdqn_finetune_combat")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--tb_logdir", type=str, default="runs/bomber_qrdqn_finetune")
    parser.add_argument("--frame_stack", type=int, default=4)

    # Fine-tune params
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--buffer_size", type=int, default=500_000)
    parser.add_argument("--learning_starts", type=int, default=20_000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--train_freq", type=int, default=2)
    parser.add_argument("--gradient_steps", type=int, default=2)
    parser.add_argument("--target_update_interval", type=int, default=2000)
    parser.add_argument("--exploration_fraction", type=float, default=0.15)
    parser.add_argument("--exploration_initial_eps", type=float, default=0.20)
    parser.add_argument("--exploration_final_eps", type=float, default=0.02)
    parser.add_argument("--n_quantiles", type=int, default=200)

    # Combat-only reward behavior
    parser.add_argument("--step_penalty", type=float, default=0.008)
    parser.add_argument("--draw_penalty", type=float, default=35.0)

    # bookkeeping
    parser.add_argument("--save_freq", type=int, default=200_000)
    parser.add_argument("--eval_freq", type=int, default=100_000, help="0 = disable eval callback")
    parser.add_argument("--eval_episodes", type=int, default=24)
    parser.add_argument("--dummy_opponent", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda":
        device = "cuda"
    elif args.device == "cpu":
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    apply_combat_reward_profile(step_penalty=args.step_penalty, draw_penalty=args.draw_penalty)

    # Small monkey-patch: keep the existing env structure, only alter base per-step term.
    # This avoids invasive env edits and preserves all termination logic.
    original_step = BombermanParallelEnv.step

    def combat_step(self, actions):
        old = original_step(self, actions)
        obs, rewards, terminations, truncations, infos = old

        for a in self.possible_agents:
            if self.hearts[a] > 0 and not terminations[a] and not truncations[a]:
                rewards[a] += -abs(BombermanParallelEnv._COMBAT_STEP_PENALTY)
        return obs, rewards, terminations, truncations, infos

    BombermanParallelEnv.step = combat_step

    env = make_vec_env(
        num_envs=args.num_envs,
        frame_stack=args.frame_stack,
        dummy_opponent=args.dummy_opponent,
    )

    load_path = args.load[:-4] if args.load.endswith(".zip") else args.load
    print(f"Fine-tuning from: {load_path}")
    model = QRDQN.load(
        load_path,
        env=env,
        device=device,
        tensorboard_log=args.tb_logdir,
    )

    # Reconfigure fine-tune hyperparameters after loading to avoid policy_kwargs mismatch.
    model.learning_rate = args.learning_rate
    model.lr_schedule = get_schedule_fn(args.learning_rate)
    model.gamma = args.gamma
    model.buffer_size = args.buffer_size
    model.learning_starts = args.learning_starts
    model.batch_size = args.batch_size
    model.gradient_steps = args.gradient_steps
    model.target_update_interval = args.target_update_interval
    model.train_freq = args.train_freq
    model._convert_train_freq()
    model.exploration_initial_eps = args.exploration_initial_eps
    model.exploration_final_eps = args.exploration_final_eps
    model.exploration_fraction = args.exploration_fraction
    model.exploration_schedule = get_linear_fn(
        args.exploration_initial_eps, args.exploration_final_eps, args.exploration_fraction
    )

    callbacks = []
    if args.save_freq > 0:
        callbacks.append(
            CheckpointCallback(
                save_freq=args.save_freq,
                save_path="checkpoints/",
                name_prefix=args.save,
                verbose=1,
            )
        )

    if args.eval_freq > 0:
        eval_env = make_vec_env(
            num_envs=1,
            frame_stack=args.frame_stack,
            dummy_opponent=False,
        )
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path="checkpoints/best_qrdqn_finetune/",
                log_path="checkpoints/eval_qrdqn_finetune/",
                eval_freq=args.eval_freq,
                n_eval_episodes=args.eval_episodes,
                deterministic=True,
                render=False,
                warn=False,
            )
        )

    callback = CallbackList(callbacks) if callbacks else None
    model.learn(total_timesteps=args.timesteps, progress_bar=False, callback=callback)
    model.save(args.save)
    print(f"Fine-tuned model saved -> {args.save}.zip")


if __name__ == "__main__":
    main()
