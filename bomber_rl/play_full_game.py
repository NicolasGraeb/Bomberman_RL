import argparse
import os
import sys
from typing import Dict, Tuple

                                                                       
                                                                 
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pygame
from stable_baselines3 import PPO
import supersuit as ss
from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage

from bomber_rl.bomber_parallel_env import BombermanParallelEnv
from bomber.constants import (
    BOMB,
    EXPLOSION_1,
    EXPLOSION_2,
    EXPLOSION_3,
    GRASS,
    WALL,
    STEPS_PER_SECOND,
    STEPS_PER_PHASE,
    TILE_SIZE,
    GRID_SIZE,
)


CELL = TILE_SIZE
WINDOW_W = GRID_SIZE * CELL
HUD_H = 140
WINDOW_H = WINDOW_W + HUD_H


def _load_sprite(path: str, size: Tuple[int, int]) -> pygame.Surface:
    img = pygame.image.load(path)
                                                                                
                                                                        
    return pygame.transform.scale(img, size)


def _assets_dir() -> str:
    return os.path.join(os.path.dirname(__file__), "..", "assets")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to SB3 PPO zip")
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
    vec_env = ss.pettingzoo_env_to_vec_env_v1(env)
                                                                      
    vec_env = ss.concat_vec_envs_v1(vec_env, 1, base_class="stable_baselines3")
    vec_env = VecTransposeImage(vec_env)
    vec_env = VecFrameStack(vec_env, n_stack=args.frame_stack, channels_order="first")

    model_path = args.model
    if model_path.endswith(".zip"):
        model_path = model_path[: -len(".zip")]
    model = PPO.load(model_path, device="cpu")
    obs = vec_env.reset()

                                                                              
                                        
    last_dir: Dict[str, str] = {"player_0": "right", "player_1": "left"}

                   
    p0_x = 18
    p1_x = WINDOW_W // 2 + 18
    hud_y = WINDOW_W + 8

    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Bomberman RL self-play (PPO)")
    clock = pygame.time.Clock()

    step_i = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

                                                                               
        actions, _ = model.predict(obs, deterministic=args.deterministic)
                                                                               
                                                    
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

                                                           
                                                                              
                                                                        
        base_ch = obs.shape[1] - 3                              
        obs_ch0 = obs[:, base_ch + 0]                                  
        obs_hp = obs[:, base_ch + 1]                                          
        obs_ammo = obs[:, base_ch + 2]                                            

                              
                                                
        map0 = obs_ch0[0]

        screen.fill((20, 20, 28))

             
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                v = int(map0[y, x])
                                                                         
                screen.blit(sprite_by_val[GRASS], (x * CELL, y * CELL))

                if v == WALL:
                    screen.blit(sprite_by_val[WALL], (x * CELL, y * CELL))
                elif v == 9:
                    screen.blit(sprite_by_val[9], (x * CELL, y * CELL))
                elif v == 8:
                    screen.blit(sprite_by_val[8], (x * CELL, y * CELL))
                elif v == BOMB:
                                           
                    anim = (step_i // 5) % 3
                    screen.blit(bomb_frames[int(anim)], (x * CELL, y * CELL))
                elif v == EXPLOSION_1:
                    screen.blit(sprite_by_val[EXPLOSION_1], (x * CELL, y * CELL))
                elif v == EXPLOSION_2:
                    screen.blit(sprite_by_val[EXPLOSION_2], (x * CELL, y * CELL))
                elif v == EXPLOSION_3:
                    screen.blit(sprite_by_val[EXPLOSION_3], (x * CELL, y * CELL))

                                                                          
        for agent_idx, pid in enumerate(["player_0", "player_1"]):
            hp_map = obs_hp[agent_idx]
            ammo_map = obs_ammo[agent_idx]
            coords = np.argwhere(hp_map > 0)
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
            screen.blit(
                player_sprite_by_key[f"{slot}_{facing}"],
                (x * CELL, y * CELL),
            )

                     
        pygame.draw.rect(screen, (24, 24, 30), pygame.Rect(0, WINDOW_W, WINDOW_W, HUD_H))
        pygame.draw.line(screen, (48, 48, 60), (WINDOW_W // 2, WINDOW_W + 12), (WINDOW_W // 2, WINDOW_H - 12), 2)

        for agent_idx, pid in enumerate(["player_0", "player_1"]):
            hearts = int(np.max(obs_hp[agent_idx]))
            bombs_av = int(np.max(obs_ammo[agent_idx]))
            p_x = p0_x if pid == "player_0" else p1_x
            screen.blit(head[pid], (p_x, hud_y + 18))

            row_center_y = hud_y + HUD_H // 2
            x = p_x + 92
                            
            for i in range(env.MAX_HEARTS):
                sprite = heart_full if i < hearts else heart_empty
                screen.blit(sprite, (x, row_center_y - ui_size_item[1] // 2))
                x += ui_size_item[0] + 4

                                
            screen.blit(bomb_icon, (x + 12, row_center_y - ui_size_item[1] // 2))
            txt = hud_font.render(f"x{bombs_av}", True, (240, 240, 240))
            screen.blit(txt, (x + 12 + ui_size_item[0] + 8, row_center_y - txt.get_height() // 2))

                          
        if bool(np.any(dones)):
            running = False

        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()


if __name__ == "__main__":
    main()

