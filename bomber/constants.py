from typing import Dict, Tuple


GRID_SIZE = 11
TILE_SIZE = 64
WINDOW_SIZE = GRID_SIZE * TILE_SIZE
HUD_HEIGHT = 128
SCREEN_HEIGHT = WINDOW_SIZE + HUD_HEIGHT

STEPS_PER_SECOND = 10
BOMB_TIMER_STEPS = 3 * STEPS_PER_SECOND
STEPS_PER_PHASE = 2
PLAYER_MOVE_INTERVAL = 3

              
GRASS = 0
WALL = 1
BOMB = 3
EXPLOSION_1 = 5
EXPLOSION_2 = 6
EXPLOSION_3 = 7

DIRECTION_DELTAS: Dict[str, Tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}

FACING_TO_SPRITE = {
    "up": "back",
    "down": "front",
    "left": "left",
    "right": "right",
}

