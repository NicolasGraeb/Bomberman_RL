from dataclasses import dataclass
from typing import Tuple


@dataclass
class Bomb:
    pos: Tuple[int, int]
    timer: int
    anim: int
    anim_tick: int


@dataclass
class Explosion:
    pos: Tuple[int, int]
    phase: int
    timer: int


@dataclass
class Player:
    player_id: str
    pos: Tuple[int, int]
    direction: str
    move_tick: int
    is_bot: bool = False

