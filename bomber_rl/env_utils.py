import supersuit as ss
from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage

from bomber_rl.bomber_parallel_env import BombermanParallelEnv


def make_vec_env(num_envs: int, frame_stack: int, dummy_opponent: bool = False):
    env = BombermanParallelEnv(dummy_opponent=dummy_opponent)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_envs, base_class="stable_baselines3")
    env = VecTransposeImage(env)
    env = VecFrameStack(env, n_stack=frame_stack, channels_order="first")
    return env
