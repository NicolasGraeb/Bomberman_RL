import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pygame

from .constants import (
    BOMB,
    BOMB_TIMER_STEPS,
    DIRECTION_DELTAS,
    EXPLOSION_1,
    EXPLOSION_2,
    EXPLOSION_3,
    FACING_TO_SPRITE,
    GRASS,
    GRID_SIZE,
    HUD_HEIGHT,
    PLAYER_MOVE_INTERVAL,
    SCREEN_HEIGHT,
    STEPS_PER_PHASE,
    STEPS_PER_SECOND,
    TILE_SIZE,
    WALL,
    WINDOW_SIZE,
)
from .models import Bomb, Explosion, Player


class BomberTestEnv:
    PLAYER_HIT_COOLDOWN_STEPS = 6
    POINTS_NEW_TILE = 1
    POINTS_REVISIT_TILE = -1

    def __init__(self) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_SIZE, SCREEN_HEIGHT))
        pygame.display.set_caption("Bomberman Core Loop Test")
        self.hud_font = pygame.font.SysFont("arial", 28, bold=True)

        self.sprites, self.bomb_frames, self.player_sprites, self.ui_sprites = self._load_sprites()
        self.grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)
        self.bombs: List[Bomb] = []
        self.explosions: List[Explosion] = []
        self.players: List[Player] = []
        self.player_stats = {
            "p1": {"hearts": 2, "bombs": 3, "points": 0},
            "p2": {"hearts": 2, "bombs": 3, "points": 0},
        }
        self.visited_tiles: Dict[str, set[Tuple[int, int]]] = {}
        self.player_hit_cooldowns = {"p1": 0, "p2": 0}
        self.max_hearts = 2
        self.game_over = False
        self.game_result_text = ""

        self.reset()

    def _load_sprites(
        self,
    ) -> Tuple[
        Dict[int, pygame.Surface],
        List[pygame.Surface],
        Dict[str, pygame.Surface],
        Dict[str, pygame.Surface],
    ]:
        assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets")
        assets_dir = os.path.abspath(assets_dir)

        sprite_files = {
            GRASS: "grass.png",
            WALL: "wall.png",
            EXPLOSION_1: "explosion_1.png",
            EXPLOSION_2: "explosion_2.png",
            EXPLOSION_3: "explosion_3.png",
        }

        sprites: Dict[int, pygame.Surface] = {}
        for tile_type, filename in sprite_files.items():
            path = os.path.join(assets_dir, filename)
            image = pygame.image.load(path).convert_alpha()
            sprites[tile_type] = pygame.transform.scale(image, (TILE_SIZE, TILE_SIZE))

        bomb_frames: List[pygame.Surface] = []
        for filename in ["bomb_1.png", "bomb_2.png", "bomb_3.png"]:
            path = os.path.join(assets_dir, filename)
            image = pygame.image.load(path).convert_alpha()
            bomb_frames.append(pygame.transform.scale(image, (TILE_SIZE, TILE_SIZE)))

        player_sprites: Dict[str, pygame.Surface] = {}
        sprite_names = [
            "p1_front",
            "p1_back",
            "p1_left",
            "p1_right",
            "p2_front",
            "p2_back",
            "p2_left",
            "p2_right",
        ]
        for name in sprite_names:
            path = os.path.join(assets_dir, f"{name}.png")
            image = pygame.image.load(path).convert_alpha()
            player_sprites[name] = pygame.transform.scale(image, (TILE_SIZE, TILE_SIZE))

        ui_sprites: Dict[str, pygame.Surface] = {}
        for name in ["heart_0", "heart_1", "bomb_1"]:
            path = os.path.join(assets_dir, f"{name}.png")
            image = pygame.image.load(path).convert_alpha()
            ui_sprites[name] = pygame.transform.scale(image, (32, 32))

        for name in ["head_p1", "head_p2"]:
            path = os.path.join(assets_dir, f"{name}.png")
            image = pygame.image.load(path).convert_alpha()
            ui_sprites[name] = pygame.transform.scale(image, (80, 80))

        sprites[BOMB] = bomb_frames[0]
        return sprites, bomb_frames, player_sprites, ui_sprites

    def reset(self) -> np.ndarray:
        self.grid.fill(GRASS)
        self.bombs.clear()
        self.explosions.clear()
        self.players.clear()
        self.player_hit_cooldowns = {"p1": 0, "p2": 0}
        self.player_stats = {
            "p1": {"hearts": self.max_hearts, "bombs": 3, "points": 0},
            "p2": {"hearts": self.max_hearts, "bombs": 3, "points": 0},
        }
        self.visited_tiles = {"p1": set(), "p2": set()}
        self.game_over = False
        self.game_result_text = ""

        self._build_walls()
        self._place_test_players()
        self._init_visited_tiles()
        return self.grid

    def _build_walls(self) -> None:
        self.grid[0, :] = WALL
        self.grid[-1, :] = WALL
        self.grid[:, 0] = WALL
        self.grid[:, -1] = WALL

        for y in range(1, GRID_SIZE - 1):
            for x in range(1, GRID_SIZE - 1):
                if y % 2 == 1 and x % 2 == 1:
                    self.grid[y, x] = WALL

    def _place_test_players(self) -> None:
        self.players = [
            Player("p1", (1, 2), "right", PLAYER_MOVE_INTERVAL, is_bot=False),
            Player("p2", (9, 8), "left", PLAYER_MOVE_INTERVAL, is_bot=True),
        ]

    def _init_visited_tiles(self) -> None:
        for player in self.players:
            self.visited_tiles[player.player_id].add(player.pos)

    def _get_player(self, player_id: str) -> Player | None:
        for player in self.players:
            if player.player_id == player_id:
                return player
        return None

    def _is_walkable(self, y: int, x: int, for_player: Player) -> bool:
        if self.grid[y, x] == WALL:
            return False

        occupied = {other.pos for other in self.players if other is not for_player}
        if (y, x) in occupied:
            return False

        bomb_positions = {bomb.pos for bomb in self.bombs}
        if (y, x) in bomb_positions:
            return False

        return True

    def _move_player(self, player: Player, direction: str) -> bool:
        dy, dx = DIRECTION_DELTAS[direction]
        y, x = player.pos
        ny, nx = y + dy, x + dx
        player.direction = direction

        if not self._is_walkable(ny, nx, for_player=player):
            return False

        player.pos = (ny, nx)
        self._apply_tile_score(player.player_id, player.pos)
        return True

    def _apply_tile_score(self, player_id: str, pos: Tuple[int, int]) -> None:
        visited = self.visited_tiles[player_id]
        if pos in visited:
            self.player_stats[player_id]["points"] += self.POINTS_REVISIT_TILE
            return
        visited.add(pos)
        self.player_stats[player_id]["points"] += self.POINTS_NEW_TILE

    def _place_bomb_for_player(self, player: Player) -> bool:
        stats = self.player_stats[player.player_id]
        if stats["bombs"] <= 0:
            return False

        y, x = player.pos
        if self.grid[y, x] != GRASS:
            return False
        if any(bomb.pos == (y, x) for bomb in self.bombs):
            return False

        self.grid[y, x] = BOMB
        self.bombs.append(Bomb(pos=(y, x), timer=BOMB_TIMER_STEPS, anim=0, anim_tick=STEPS_PER_SECOND))
        stats["bombs"] -= 1
        return True

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if self.game_over:
            return

        p1 = self._get_player("p1")
        if p1 is None or self.player_stats["p1"]["hearts"] <= 0:
            return

        key_to_direction = {
            pygame.K_w: "up",
            pygame.K_s: "down",
            pygame.K_a: "left",
            pygame.K_d: "right",
        }

        if event.key in key_to_direction:
            self._move_player(p1, key_to_direction[event.key])
        elif event.key == pygame.K_SPACE:
            self._place_bomb_for_player(p1)

    def _explosion_cells(self, y: int, x: int) -> List[Tuple[int, int]]:
        cells = [(y, x)]
        for dy, dx in DIRECTION_DELTAS.values():
            ny, nx = y + dy, x + dx
            if self.grid[ny, nx] != WALL:
                cells.append((ny, nx))
        return cells

    def _trigger_bomb(self, y: int, x: int) -> None:
        for cy, cx in self._explosion_cells(y, x):
            self.grid[cy, cx] = EXPLOSION_1
            self.explosions.append(Explosion((cy, cx), phase=1, timer=STEPS_PER_PHASE))

    def _try_move_player(self, player: Player) -> None:
        y, x = player.pos
        directions = list(DIRECTION_DELTAS.keys())
        random.shuffle(directions)

        for direction in directions:
            dy, dx = DIRECTION_DELTAS[direction]
            ny, nx = y + dy, x + dx
            if not self._is_walkable(ny, nx, for_player=player):
                continue
            player.pos = (ny, nx)
            player.direction = direction
            self._apply_tile_score(player.player_id, player.pos)
            return

        player.direction = random.choice(directions)

    def _update_players(self) -> None:
        for player in self.players:
            if not player.is_bot:
                continue
            if self.player_stats[player.player_id]["hearts"] <= 0:
                continue
            player.move_tick -= 1
            if player.move_tick <= 0:
                self._try_move_player(player)
                player.move_tick = PLAYER_MOVE_INTERVAL

    def _apply_explosion_damage(self) -> None:
        for player in self.players:
            pid = player.player_id
            if self.player_stats[pid]["hearts"] <= 0:
                continue
            if self.player_hit_cooldowns[pid] > 0:
                continue

            y, x = player.pos
            if self.grid[y, x] in (EXPLOSION_1, EXPLOSION_2, EXPLOSION_3):
                self.player_stats[pid]["hearts"] -= 1
                self.player_hit_cooldowns[pid] = self.PLAYER_HIT_COOLDOWN_STEPS

    def _update_player_cooldowns(self) -> None:
        for pid in self.player_hit_cooldowns:
            if self.player_hit_cooldowns[pid] > 0:
                self.player_hit_cooldowns[pid] -= 1

    def _check_game_end(self) -> None:
        if self.game_over:
            return

        p1_hearts = self.player_stats["p1"]["hearts"]
        p2_hearts = self.player_stats["p2"]["hearts"]
        p1_bombs = self.player_stats["p1"]["bombs"]
        p2_bombs = self.player_stats["p2"]["bombs"]

        if p1_hearts <= 0 and p2_hearts <= 0:
            self.game_over = True
            self.game_result_text = "REMIS"
            return
        if p1_hearts <= 0:
            self.game_over = True
            self.game_result_text = "P2 WYGRYWA"
            return
        if p2_hearts <= 0:
            self.game_over = True
            self.game_result_text = "P1 WYGRYWA"
            return

        if p1_bombs <= 0 and p2_bombs <= 0:
            self.game_over = True
            self.game_result_text = "REMIS (BRAK BOMB)"

    def _update_bombs(self) -> None:
        exploded_positions: List[Tuple[int, int]] = []
        for bomb in self.bombs:
            bomb.timer -= 1
            bomb.anim_tick -= 1
            if bomb.anim_tick <= 0:
                bomb.anim = (bomb.anim + 1) % len(self.bomb_frames)
                bomb.anim_tick = STEPS_PER_SECOND
            if bomb.timer <= 0:
                exploded_positions.append(bomb.pos)

        if exploded_positions:
            pending = set(exploded_positions)
            self.bombs = [bomb for bomb in self.bombs if bomb.pos not in pending]
            for y, x in exploded_positions:
                self._trigger_bomb(y, x)

    def _update_explosions(self) -> None:
        finished_indices: List[int] = []
        for idx, explosion in enumerate(self.explosions):
            explosion.timer -= 1
            if explosion.timer > 0:
                continue

            y, x = explosion.pos
            if explosion.phase == 1:
                explosion.phase = 2
                explosion.timer = STEPS_PER_PHASE
                self.grid[y, x] = EXPLOSION_2
            elif explosion.phase == 2:
                explosion.phase = 3
                explosion.timer = STEPS_PER_PHASE
                self.grid[y, x] = EXPLOSION_3
            else:
                self.grid[y, x] = GRASS
                finished_indices.append(idx)

        for idx in reversed(finished_indices):
            self.explosions.pop(idx)

    def update(self) -> None:
        if self.game_over:
            return
        self._update_player_cooldowns()
        self._update_players()
        self._update_bombs()
        self._update_explosions()
        self._apply_explosion_damage()
        self._check_game_end()

    def render(self) -> None:
        bomb_anim_by_pos = {bomb.pos: bomb.anim for bomb in self.bombs}

        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                tile_value = int(self.grid[y, x])
                pos_px = (x * TILE_SIZE, y * TILE_SIZE)

                base_sprite = self.sprites[WALL] if tile_value == WALL else self.sprites[GRASS]
                self.screen.blit(base_sprite, pos_px)

                if tile_value == BOMB:
                    frame_idx = bomb_anim_by_pos.get((y, x), 0)
                    self.screen.blit(self.bomb_frames[frame_idx], pos_px)
                elif tile_value in (EXPLOSION_1, EXPLOSION_2, EXPLOSION_3):
                    self.screen.blit(self.sprites[tile_value], pos_px)

        for player in self.players:
            y, x = player.pos
            facing = FACING_TO_SPRITE[player.direction]
            sprite_key = f"{player.player_id}_{facing}"
            self.screen.blit(self.player_sprites[sprite_key], (x * TILE_SIZE, y * TILE_SIZE))

        self._render_hud()
        pygame.display.flip()

    def _render_hud(self) -> None:
        hud_top = WINDOW_SIZE
        pygame.draw.rect(self.screen, (24, 24, 30), (0, hud_top, WINDOW_SIZE, HUD_HEIGHT))
        pygame.draw.line(
            self.screen,
            (48, 48, 60),
            (WINDOW_SIZE // 2, hud_top + 12),
            (WINDOW_SIZE // 2, hud_top + HUD_HEIGHT - 12),
            2,
        )

        self._render_player_hud("p1", start_x=18, hud_top=hud_top)
        self._render_player_hud("p2", start_x=(WINDOW_SIZE // 2) + 18, hud_top=hud_top)

        if self.game_over:
            result_surface = self.hud_font.render(self.game_result_text, True, (255, 220, 120))
            result_x = (WINDOW_SIZE - result_surface.get_width()) // 2
            self.screen.blit(result_surface, (result_x, 8))

    def _render_player_hud(self, player_id: str, start_x: int, hud_top: int) -> None:
        stats = self.player_stats[player_id]
        head = self.ui_sprites[f"head_{player_id}"]
        heart_full = self.ui_sprites["heart_1"]
        heart_empty = self.ui_sprites["heart_0"]
        bomb = self.ui_sprites["bomb_1"]

        row_center_y = hud_top + (HUD_HEIGHT // 2)
        head_top = row_center_y - (head.get_height() // 2)
        item_top = row_center_y - (heart_full.get_height() // 2)

        self.screen.blit(head, (start_x, head_top))

        x = start_x + head.get_width() + 12
        for i in range(self.max_hearts):
            sprite = heart_full if i < stats["hearts"] else heart_empty
            self.screen.blit(sprite, (x, item_top))
            x += 36

        x += 12
        self.screen.blit(bomb, (x, item_top))
        text_surface = self.hud_font.render(f"x{stats['bombs']}", True, (240, 240, 240))
        text_y = row_center_y - (text_surface.get_height() // 2)
        self.screen.blit(text_surface, (x + bomb.get_width() + 8, text_y))

        points_surface = self.hud_font.render(f"PKT {stats['points']}", True, (255, 220, 120))
        self.screen.blit(points_surface, (start_x + 220, text_y))


