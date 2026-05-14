import argparse
import os
import sys
from typing import Dict, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pygame
import supersuit as ss
from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage

from bomber.constants import EXPLOSION_1, EXPLOSION_2, EXPLOSION_3, GRASS, GRID_SIZE, STEPS_PER_PHASE, TILE_SIZE, WALL
from bomber_rl.bomber_parallel_env import BombermanParallelEnv
from bomber_rl.model_loading import load_sb3_model


CELL = TILE_SIZE
WINDOW_W = GRID_SIZE * CELL
HUD_H = 160
WINDOW_H = WINDOW_W + HUD_H


def _load_sprite(path: str, size: Tuple[int, int]) -> pygame.Surface:
    img = pygame.image.load(path)
    return pygame.transform.scale(img, size)


def _assets_dir() -> str:
    return os.path.join(os.path.dirname(__file__), "..", "assets")


def _human_action_from_keys() -> int:
    keys = pygame.key.get_pressed()
    if keys[pygame.K_SPACE]:
        return 5
    if keys[pygame.K_w]:
        return 1
    if keys[pygame.K_s]:
        return 2
    if keys[pygame.K_a]:
        return 3
    if keys[pygame.K_d]:
        return 4
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to SB3 QRDQN/DQN zip")
    parser.add_argument("--algo", type=str, default="auto", choices=["auto", "dqn", "qrdqn"])
    parser.add_argument("--human", type=str, default="player_0", choices=["player_0", "player_1"])
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--frame_stack", type=int, default=4)
    args = parser.parse_args()

    assets_dir = os.path.abspath(_assets_dir())
    pygame.init()

    sprite_by_val = {
        GRASS: _load_sprite(os.path.join(assets_dir, "grass.png"), (CELL, CELL)),
        WALL: _load_sprite(os.path.join(assets_dir, "wall.png"), (CELL, CELL)),
        EXPLOSION_1: _load_sprite(os.path.join(assets_dir, "explosion_1.png"), (CELL, CELL)),
        EXPLOSION_2: _load_sprite(os.path.join(assets_dir, "explosion_2.png"), (CELL, CELL)),
        EXPLOSION_3: _load_sprite(os.path.join(assets_dir, "explosion_3.png"), (CELL, CELL)),
        8: _load_sprite(os.path.join(assets_dir, "coin.png"), (CELL, CELL)),
        9: _load_sprite(os.path.join(assets_dir, "spikes.png"), (CELL, CELL)),
    }
    bomb_frames = [
        _load_sprite(os.path.join(assets_dir, "bomb_1.png"), (CELL, CELL)),
        _load_sprite(os.path.join(assets_dir, "bomb_2.png"), (CELL, CELL)),
        _load_sprite(os.path.join(assets_dir, "bomb_3.png"), (CELL, CELL)),
    ]

    player_sprite_by_key: Dict[str, pygame.Surface] = {}
    for pid in ["p0", "p1"]:
        for facing in ["front", "back", "left", "right"]:
            base = f"p{int(pid[1]) + 1}_{facing}"
            player_sprite_by_key[f"{pid}_{facing}"] = _load_sprite(
                os.path.join(assets_dir, f"{base}.png"), (CELL, CELL)
            )

    hud_font = pygame.font.SysFont("arial", 22, bold=True)
    hud_font_small = pygame.font.SysFont("arial", 18, bold=True)
    ui_size_head = (80, 80)
    ui_size_item = (32, 32)
    head = {
        "player_0": _load_sprite(os.path.join(assets_dir, "head_p1.png"), ui_size_head),
        "player_1": _load_sprite(os.path.join(assets_dir, "head_p2.png"), ui_size_head),
    }
    heart_full = _load_sprite(os.path.join(assets_dir, "heart_1.png"), ui_size_item)
    heart_empty = _load_sprite(os.path.join(assets_dir, "heart_0.png"), ui_size_item)
    bomb_icon = _load_sprite(os.path.join(assets_dir, "bomb_1.png"), ui_size_item)

    env = BombermanParallelEnv()
    obs_channels_per_frame = env.observation_space("player_0").shape[2]
    vec_env = ss.pettingzoo_env_to_vec_env_v1(env)
    vec_env = ss.concat_vec_envs_v1(vec_env, 1, base_class="stable_baselines3")
    vec_env = VecTransposeImage(vec_env)
    vec_env = VecFrameStack(vec_env, n_stack=args.frame_stack, channels_order="first")

    model = load_sb3_model(args.model, algo=args.algo, device="cpu")
    obs = vec_env.reset()

    human_agent = args.human
    model_agent = "player_1" if human_agent == "player_0" else "player_0"
    agent_to_slot = {"player_0": 0, "player_1": 1}
    human_slot = agent_to_slot[human_agent]
    model_slot = agent_to_slot[model_agent]

    last_dir: Dict[str, str] = {"player_0": "right", "player_1": "left"}

    p0_x = 18
    p1_x = WINDOW_W // 2 + 18
    hud_y = WINDOW_W + 8

    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Bomberman: Gracz vs QRDQN")
    clock = pygame.time.Clock()

    step_i = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        human_action = _human_action_from_keys()
        model_obs = obs[model_slot][None, ...]
        model_action_arr, _ = model.predict(model_obs, deterministic=args.deterministic)
        model_action = int(model_action_arr[0])

        actions = np.zeros((2,), dtype=np.int64)
        actions[human_slot] = human_action
        actions[model_slot] = model_action

        for i, pid in enumerate(env.possible_agents):
            act = int(actions[i])
            if act == 1:
                last_dir[pid] = "up"
            elif act == 2:
                last_dir[pid] = "down"
            elif act == 3:
                last_dir[pid] = "left"
            elif act == 4:
                last_dir[pid] = "right"

        obs, rewards, dones, infos = vec_env.step(actions)
        step_i += 1

        base_ch = obs.shape[1] - obs_channels_per_frame
        obs_walls = obs[:, base_ch + 0]
        obs_bombs = obs[:, base_ch + 1]
        obs_fire = obs[:, base_ch + 2]
        obs_coin = obs[:, base_ch + 3]
        obs_spikes = obs[:, base_ch + 4]
        obs_self = obs[:, base_ch + 5]
        obs_hearts_plane = obs[:, base_ch + 7]
        obs_bombs_plane = obs[:, base_ch + 8]

        map_walls = obs_walls[0]
        map_bombs = obs_bombs[0]
        map_fire = obs_fire[0]
        map_coin = obs_coin[0]
        map_spikes = obs_spikes[0]

        screen.fill((20, 20, 28))

        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                screen.blit(sprite_by_val[GRASS], (x * CELL, y * CELL))
                if map_walls[y, x] > 127:
                    screen.blit(sprite_by_val[WALL], (x * CELL, y * CELL))
                elif map_coin[y, x] > 127:
                    screen.blit(sprite_by_val[8], (x * CELL, y * CELL))
                elif map_spikes[y, x] > 127:
                    screen.blit(sprite_by_val[9], (x * CELL, y * CELL))
                elif map_bombs[y, x] > 0:
                    anim = (step_i // 5) % 3
                    screen.blit(bomb_frames[int(anim)], (x * CELL, y * CELL))
                elif map_fire[y, x] > 127:
                    phase = (step_i // max(1, STEPS_PER_PHASE)) % 3
                    screen.blit(sprite_by_val[5 + phase], (x * CELL, y * CELL))

        for agent_idx, pid in enumerate(["player_0", "player_1"]):
            hearts_now = int(
                round((float(np.max(obs_hearts_plane[agent_idx])) / 255.0) * BombermanParallelEnv.MAX_HEARTS)
            )
            if hearts_now <= 0:
                continue
            coords = np.argwhere(obs_self[agent_idx] > 127)
            if coords.size == 0:
                continue
            y, x = int(coords[0, 0]), int(coords[0, 1])
            dir_ = last_dir[pid]

            if dir_ == "up":
                facing = "back"
            elif dir_ == "down":
                facing = "front"
            else:
                facing = dir_

            slot = "p0" if pid == "player_0" else "p1"
            screen.blit(player_sprite_by_key[f"{slot}_{facing}"], (x * CELL, y * CELL))

        pygame.draw.rect(screen, (24, 24, 30), pygame.Rect(0, WINDOW_W, WINDOW_W, HUD_H))
        pygame.draw.line(screen, (48, 48, 60), (WINDOW_W // 2, WINDOW_W + 12), (WINDOW_W // 2, WINDOW_H - 12), 2)

        for agent_idx, pid in enumerate(["player_0", "player_1"]):
            hearts = int(round((float(np.max(obs_hearts_plane[agent_idx])) / 255.0) * BombermanParallelEnv.MAX_HEARTS))
            bombs_av = int(round((float(np.max(obs_bombs_plane[agent_idx])) / 255.0) * BombermanParallelEnv.MAX_BOMBS))
            p_x = p0_x if pid == "player_0" else p1_x
            screen.blit(head[pid], (p_x, hud_y + 18))

            row_center_y = hud_y + HUD_H // 2
            x = p_x + 92
            for i in range(BombermanParallelEnv.MAX_HEARTS):
                sprite = heart_full if i < hearts else heart_empty
                screen.blit(sprite, (x, row_center_y - ui_size_item[1] // 2))
                x += ui_size_item[0] + 4

            screen.blit(bomb_icon, (x + 12, row_center_y - ui_size_item[1] // 2))
            txt = hud_font.render(f"x{bombs_av}", True, (240, 240, 240))
            screen.blit(txt, (x + 12 + ui_size_item[0] + 8, row_center_y - txt.get_height() // 2))

        controls = hud_font_small.render("Sterowanie: W A S D + SPACE", True, (210, 210, 210))
        side = "lewa" if human_agent == "player_0" else "prawa"
        player_info = hud_font_small.render(f"Ty: {human_agent} ({side} strona)  |  AI: {model_agent}", True, (255, 220, 120))
        screen.blit(controls, (16, WINDOW_H - 42))
        screen.blit(player_info, (16, WINDOW_H - 22))

        if bool(np.any(dones)):
            running = False

        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()


if __name__ == "__main__":
    main()
