import argparse

import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

import supersuit as ss

from bomber_rl.bomber_parallel_env import BombermanParallelEnv


class SmallBomberCNN(BaseFeaturesExtractor):
    """
    Custom CNN for tiny (11x11x3) observations.
    SB3 default NatureCNN expects larger images, so we use small 3x3 convolutions.
    """

    def __init__(self, observation_space, features_dim: int = 512):
        super().__init__(observation_space, features_dim)

                                                         
        n_input_channels = observation_space.shape[0]

        self.net = nn.Sequential(
            nn.Conv2d(n_input_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

                                          
        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.net(sample).shape[1]

        self.proj = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
            nn.Linear(features_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = self.net(observations)
        return self.proj(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--save", type=str, default="ppo_bomberman_selfplay")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--tb_logdir", type=str, default="runs/bomber_selfplay")
    parser.add_argument("--frame_stack", type=int, default=4)
    args = parser.parse_args()

    if args.device == "cuda":
        device = "cuda"
    elif args.device == "cpu":
        device = "cpu"
    else:
                                
                                                                                
        if torch.cuda.is_available():
            major, _minor = torch.cuda.get_device_capability()
                                                                                 
            if major >= 11:
                device = "cpu"
            else:
                device = "cuda"
        else:
            device = "cpu"
    print("Using device:", device)

    env = BombermanParallelEnv()

                                                                     
    env = ss.pettingzoo_env_to_vec_env_v1(env)
                                                        
                                                                           
    env = ss.concat_vec_envs_v1(env, args.num_envs, base_class="stable_baselines3")

                                                                          
    env = VecTransposeImage(env)
                                                                                 
    env = VecFrameStack(env, n_stack=args.frame_stack, channels_order="first")

    model = PPO(
        "CnnPolicy",
        env,
        verbose=1,
        device=device,
        tensorboard_log=args.tb_logdir,
        batch_size=512,
        n_steps=2048,
        learning_rate=3e-4,
        gamma=0.995,
        ent_coef=0.05,
        policy_kwargs={
            "features_extractor_class": SmallBomberCNN,
            "features_extractor_kwargs": {"features_dim": 512},
            "net_arch": {"pi": [512, 256], "vf": [512, 256]},
        },
    )

    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    model.save(args.save)


if __name__ == "__main__":
    main()

