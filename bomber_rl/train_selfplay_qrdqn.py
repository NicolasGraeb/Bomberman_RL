import argparse

import torch
import torch.nn as nn
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from bomber_rl.env_utils import make_vec_env

try:
    from sb3_contrib import QRDQN
except ImportError as exc:
    raise ImportError(
        "Brakuje pakietu sb3-contrib (QRDQN). Zainstaluj: pip install sb3-contrib"
    ) from exc


class SmallBomberCNN(BaseFeaturesExtractor):
    """
    Custom CNN for tiny (11x11xN) observations.
    """

    def __init__(self, observation_space, features_dim: int = 512):
        super().__init__(observation_space, features_dim)

        n_input_channels = observation_space.shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            n_conv = int(self.cnn(sample).shape[1])

        self.net = nn.Sequential(
            self.cnn,
            nn.Linear(n_conv, 256),
            nn.ReLU(),
        )

        self.proj = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(observations))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=12_000_000)
    parser.add_argument("--save", type=str, default="qrdqn_bomberman_selfplay")
    parser.add_argument("--load", type=str, default=None, help="Path to pretrained model for fine-tuning")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--tb_logdir", type=str, default="runs/bomber_qrdqn")
    parser.add_argument("--frame_stack", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--buffer_size", type=int, default=500_000)
    parser.add_argument("--learning_starts", type=int, default=30_000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--train_freq", type=int, default=2)
    parser.add_argument("--gradient_steps", type=int, default=2)
    parser.add_argument("--target_update_interval", type=int, default=2500)
    parser.add_argument("--exploration_fraction", type=float, default=0.25)
    parser.add_argument("--exploration_final_eps", type=float, default=0.03)
    parser.add_argument("--n_quantiles", type=int, default=200)
    parser.add_argument("--save_freq", type=int, default=250_000)
    parser.add_argument("--dummy_opponent", action="store_true")
    parser.add_argument("--eval_freq", type=int, default=100_000, help="0 = disable eval callback")
    parser.add_argument("--eval_episodes", type=int, default=20)
    args = parser.parse_args()

    if args.device == "cuda":
        device = "cuda"
    elif args.device == "cpu":
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    env = make_vec_env(
        num_envs=args.num_envs,
        frame_stack=args.frame_stack,
        dummy_opponent=args.dummy_opponent,
    )

    policy_kwargs = {
        "features_extractor_class": SmallBomberCNN,
        "features_extractor_kwargs": {"features_dim": 512},
        "net_arch": [512, 256],
        "n_quantiles": args.n_quantiles,
    }

    if args.load is not None:
        load_path = args.load[:-4] if args.load.endswith(".zip") else args.load
        print(f"Fine-tuning from: {load_path}")
        model = QRDQN.load(
            load_path,
            env=env,
            device=device,
            tensorboard_log=args.tb_logdir,
            learning_rate=args.learning_rate,
        )
        print("Loaded QR-DQN checkpoint.")
    else:
        model = QRDQN(
            "CnnPolicy",
            env,
            verbose=1,
            device=device,
            tensorboard_log=args.tb_logdir,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            train_freq=args.train_freq,
            gradient_steps=args.gradient_steps,
            target_update_interval=args.target_update_interval,
            exploration_fraction=args.exploration_fraction,
            exploration_initial_eps=1.0,
            exploration_final_eps=args.exploration_final_eps,
            policy_kwargs=policy_kwargs,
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
                best_model_save_path="checkpoints/best_qrdqn/",
                log_path="checkpoints/eval_qrdqn/",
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
    print(f"Model saved -> {args.save}.zip")


if __name__ == "__main__":
    main()
