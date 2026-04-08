from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from gymnasium import spaces
from pettingzoo.utils import ParallelEnv


Coord = Tuple[int, int]


@dataclass
class Bomb:
    pos: Coord
    timer: int
    owner: str


@dataclass
class ActiveExplosion:
    owner: str
    cells: List[Coord]
    phase: int        
    timer: int                                


class BombermanParallelEnv(ParallelEnv):
    """
    Minimal Bomberman 1v1 for PettingZoo ParallelEnv.

    Observation: 11x11x3 uint8
      channel 0: walls=1, bombs=3, fire phases: 5/6/7, coin=8, spikes=9
      channel 1: hearts map (player pos value = 0..2)
      channel 2: ammo map (player pos value = 0..4)
    """

    metadata = {"render_modes": []}

    GRID_SIZE = 11
    BOMB_TIMER_STEPS = 30                
    EXP_PHASE_STEPS = 3                                 
    INVINCIBLE_STEPS = 10
    MAX_HEARTS = 2
    MAX_BOMBS = 4
    DRAW_PENALTY = 50.0
    COIN_REWARD = 5.0
    KILL_REWARD = 150.0
    SELF_HIT_PENALTY = 40.0
    SUICIDE_PENALTY = 120.0
    BOMB_NEAR_ENEMY_RADIUS = 3
    BOMB_NEAR_ENEMY_ESCAPE_REWARD = 12.0

                   
                                                          
    ACTIONS = 6

                                  
    WALL = 1
    BOMB = 3
    FIRE_1 = 5
    FIRE_2 = 6
    FIRE_3 = 7
    COIN = 8
    SPIKES = 9

    def __init__(self, seed: int | None = None, render_mode=None):
        super().__init__()
        self.possible_agents = ["player_0", "player_1"]
        self.agents = self.possible_agents.copy()

        self._rng = np.random.default_rng(seed)
        self.render_mode = render_mode

        self.observation_spaces: Dict[str, spaces.Space] = {
                                                                                    
                                                                                                     
            a: spaces.Box(
                low=0,
                high=255,
                shape=(self.GRID_SIZE, self.GRID_SIZE, 3),
                dtype=np.uint8,
            )
            for a in self.possible_agents
        }
        self.action_spaces: Dict[str, spaces.Space] = {
            a: spaces.Discrete(self.ACTIONS) for a in self.possible_agents
        }

        self._static: np.ndarray = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=np.uint8)

        self._player_pos: Dict[str, Coord] = {}
        self.hearts: Dict[str, int] = {}
        self.bombs_available: Dict[str, int] = {}
        self.invincible_timer: Dict[str, int] = {}
        self._escape_bonus_candidates: Dict[str, Coord | None] = {}

        self.bombs: List[Bomb] = []
        self.explosions: List[ActiveExplosion] = []
        self.coin_pos: Coord | None = None
        self.spike_positions: set[Coord] = set()

        self._terminated = False
        self._step_count = 0

    def observation_space(self, agent: str) -> spaces.Space:                          
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:                          
        return self.action_spaces[agent]

    def _spawn_positions(self) -> Dict[str, Coord]:
                                                                
                                                    
                                                  
                                                  
        return {"player_0": (1, 2), "player_1": (9, 8)}

    def _is_wall(self, y: int, x: int) -> bool:
        return self._static[y, x] == self.WALL

    def _is_occupied_by_bomb(self, pos: Coord) -> bool:
        return any(b.pos == pos for b in self.bombs)

    def _reset_static_map(self) -> None:
        g = self.GRID_SIZE
        static = np.zeros((g, g), dtype=np.uint8)

                      
        static[0, :] = self.WALL
        static[-1, :] = self.WALL
        static[:, 0] = self.WALL
        static[:, -1] = self.WALL

                                               
        for y in range(1, g - 1):
            for x in range(1, g - 1):
                if (y % 2 == 1) and (x % 2 == 1):
                    static[y, x] = self.WALL

        self._static = static

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.agents = self.possible_agents.copy()
        self._terminated = False
        self._step_count = 0

        self._reset_static_map()
        self._player_pos = self._spawn_positions()

        self.hearts = {a: self.MAX_HEARTS for a in self.possible_agents}
        self.bombs_available = {a: self.MAX_BOMBS for a in self.possible_agents}
        self.invincible_timer = {a: 0 for a in self.possible_agents}
        self._escape_bonus_candidates = {a: None for a in self.possible_agents}

        self.bombs = []
        self.explosions = []
        self.coin_pos = None
        self.spike_positions = set()
        self._place_coin_and_spikes()

        obs = self._get_observations()
        infos = {a: {} for a in self.possible_agents}
        return obs, infos

    def _place_coin_and_spikes(self) -> None:
                                                 
        candidates: List[Coord] = []
        occupied = set(self._spawn_positions().values())
        for y in range(1, self.GRID_SIZE - 1):
            for x in range(1, self.GRID_SIZE - 1):
                if self._static[y, x] != 0:
                    continue
                if (y, x) in occupied:
                    continue
                candidates.append((y, x))

        if len(candidates) < 4:
            return

        self._rng.shuffle(candidates)
        self.coin_pos = candidates[0]
        self.spike_positions = set(candidates[1:4])                    

    def _get_observations(self) -> Dict[str, np.ndarray]:
        g = self.GRID_SIZE
        obs: Dict[str, np.ndarray] = {}

                                                                                  
        fire_phase = np.zeros((g, g), dtype=np.uint8)           
        explosion_cells: set[Coord] = set()
        for ex in self.explosions:
            for (y, x) in ex.cells:
                explosion_cells.add((y, x))
                fire_phase[y, x] = max(fire_phase[y, x], ex.phase)

        fire_value = np.zeros((g, g), dtype=np.uint8)
        fire_value[fire_phase == 1] = self.FIRE_1
        fire_value[fire_phase == 2] = self.FIRE_2
        fire_value[fire_phase == 3] = self.FIRE_3

                            
        bomb_map = np.zeros((g, g), dtype=np.uint8)
        for b in self.bombs:
            y, x = b.pos
            bomb_map[y, x] = self.BOMB

        for agent in self.possible_agents:
            ch0 = self._static.copy()
                                    
            if self.coin_pos is not None:
                cy, cx = self.coin_pos
                ch0[cy, cx] = self.COIN
            for sy, sx in self.spike_positions:
                ch0[sy, sx] = self.SPIKES
                              
            ch0 = np.where(bomb_map == self.BOMB, self.BOMB, ch0)
            ch0 = np.where(fire_value > 0, fire_value, ch0)

                                
            ch1 = np.zeros((g, g), dtype=np.uint8)
            ch2 = np.zeros((g, g), dtype=np.uint8)
            if self.hearts[agent] > 0:
                y, x = self._player_pos[agent]
                ch1[y, x] = self.hearts[agent]
                ch2[y, x] = self.bombs_available[agent]

            obs[agent] = np.stack([ch0, ch1, ch2], axis=-1).astype(np.uint8)

        return obs

    def _move_delta(self, action: int) -> Coord:
                                    
        return {
            1: (-1, 0),      
            2: (1, 0),        
            3: (0, -1),        
            4: (0, 1),         
        }[action]

    def _manhattan_distance(self, a: Coord, b: Coord) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _try_move(self, agent: str, action: int) -> Tuple[Coord, float]:
        if self.hearts[agent] <= 0:
            return self._player_pos[agent], 0.0

        if action == 0 or action == 5:
            return self._player_pos[agent], 0.0

        y, x = self._player_pos[agent]
        dy, dx = self._move_delta(action)
        ny, nx = y + dy, x + dx

                                                                          
        if not (0 <= ny < self.GRID_SIZE and 0 <= nx < self.GRID_SIZE):
            return (y, x), -0.1

        target_static = self._static[ny, nx]
        if target_static == self.WALL:
            return (y, x), -0.1

                              
        if self._is_occupied_by_bomb((ny, nx)):
            return (y, x), 0.0

                                                           
        return (ny, nx), 0.0

    def _place_bomb(self, agent: str) -> float:
        if self.hearts[agent] <= 0:
            return 0.0
        if self.bombs_available[agent] <= 0:
            return 0.0

        pos = self._player_pos[agent]
        y, x = pos

                                                                        
        if self._static[y, x] != 0:
            return 0.0
        if self._is_occupied_by_bomb(pos):
            return 0.0

        self.bombs_available[agent] -= 1
        self.bombs.append(Bomb(pos=pos, timer=self.BOMB_TIMER_STEPS, owner=agent))
        other = self.possible_agents[1 - self.possible_agents.index(agent)]
        enemy_pos = self._player_pos[other]
        if self._manhattan_distance(pos, enemy_pos) <= self.BOMB_NEAR_ENEMY_RADIUS:
                                                                                  
            self._escape_bonus_candidates[agent] = pos
        else:
            self._escape_bonus_candidates[agent] = None
        return -0.5

    def _apply_bomb_escape_bonus(
        self,
        prev_positions: Dict[str, Coord],
        rewards: Dict[str, float],
    ) -> None:
        for agent in self.possible_agents:
            bomb_pos = self._escape_bonus_candidates.get(agent)
            if bomb_pos is None:
                continue
            if self.hearts[agent] <= 0:
                self._escape_bonus_candidates[agent] = None
                continue

            prev_dist = self._manhattan_distance(prev_positions[agent], bomb_pos)
            cur_dist = self._manhattan_distance(self._player_pos[agent], bomb_pos)
            if cur_dist > prev_dist:
                rewards[agent] += self.BOMB_NEAR_ENEMY_ESCAPE_REWARD
                self._escape_bonus_candidates[agent] = None

    def _apply_tile_effects(
        self,
        prev_positions: Dict[str, Coord],
        rewards: Dict[str, float],
        terminations: Dict[str, bool],
    ) -> None:
        for agent in self.possible_agents:
            if self.hearts[agent] <= 0:
                continue

            prev_pos = prev_positions[agent]
            cur_pos = self._player_pos[agent]

                                                      
            if self.coin_pos is not None and cur_pos == self.coin_pos:
                self.coin_pos = None
                rewards[agent] += self.COIN_REWARD

                                                        
            if cur_pos != prev_pos and cur_pos in self.spike_positions:
                if self.invincible_timer[agent] <= 0:
                    self.hearts[agent] -= 1
                    rewards[agent] -= 20.0
                    self.invincible_timer[agent] = self.INVINCIBLE_STEPS
                    if self.hearts[agent] <= 0:
                        terminations["player_0"] = True
                        terminations["player_1"] = True

    def _trigger_explosion_from_bomb(self, bomb: Bomb) -> None:
        owner = bomb.owner
        y, x = bomb.pos

                                                                   
        candidates = [(y, x), (y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
        cells: List[Coord] = []
        for cy, cx in candidates:
            if self._is_wall(cy, cx):
                continue
            cells.append((cy, cx))

        self.explosions.append(
            ActiveExplosion(owner=owner, cells=cells, phase=1, timer=self.EXP_PHASE_STEPS)
        )

    def _build_fire_owner_map(self) -> Dict[Coord, str]:
                                                                                                
                                                                                       
        owner_map: Dict[Coord, str] = {}
        for ex in self.explosions:
            for c in ex.cells:
                if c not in owner_map:
                    owner_map[c] = ex.owner
        return owner_map

    def _apply_explosion_damage(self, rewards: Dict[str, float], terminations: Dict[str, bool]) -> None:
                                                                      
        for agent in self.possible_agents:
            if self.hearts[agent] <= 0:
                continue
            y, x = self._player_pos[agent]
            if self._static[y, x] == self.WALL:
                                     
                continue

            on_fire = False
            attacker = None
            for ex in self.explosions:
                if (y, x) in ex.cells:
                    on_fire = True
                    attacker = ex.owner
                    break

            if not on_fire:
                continue
            if self.invincible_timer[agent] > 0:
                continue

            self.hearts[agent] -= 1
            self.invincible_timer[agent] = self.INVINCIBLE_STEPS

            if attacker == agent:
                                                              
                rewards[agent] -= self.SELF_HIT_PENALTY
                if self.hearts[agent] <= 0:
                    rewards[agent] -= self.SUICIDE_PENALTY
            else:
                                                                                
                rewards[agent] -= 20.0
                                                    
                if self.hearts[agent] <= 0 and attacker is not None:
                    rewards[attacker] += self.KILL_REWARD

                                                                                                  
        if any(self.hearts[a] <= 0 for a in self.possible_agents):
            for a in self.possible_agents:
                terminations[a] = True

    def _refund_bomb_slots_from_expired_explosions(self) -> None:
        remaining: List[ActiveExplosion] = []
        for ex in self.explosions:
            ex.timer -= 1
            if ex.timer > 0:
                remaining.append(ex)
                continue

                              
            if ex.phase == 1:
                ex.phase = 2
                ex.timer = self.EXP_PHASE_STEPS
                remaining.append(ex)
            elif ex.phase == 2:
                ex.phase = 3
                ex.timer = self.EXP_PHASE_STEPS
                remaining.append(ex)
            else:
                                                                               
                pass

        self.explosions = remaining

    def _decrement_invincibility(self) -> None:
        for a in self.possible_agents:
            if self.invincible_timer[a] > 0:
                self.invincible_timer[a] -= 1

    def step(self, actions: Dict[str, int]):
        if self._terminated:
                                                                                           
            obs = self._get_observations()
            rewards = {a: 0.0 for a in self.possible_agents}
            terminations = {a: True for a in self.possible_agents}
            truncations = {a: False for a in self.possible_agents}
            infos = {a: {} for a in self.possible_agents}
            return obs, rewards, terminations, truncations, infos

        self._step_count += 1

                                             
        rewards: Dict[str, float] = {
            a: -0.01 for a in self.possible_agents if self.hearts[a] > 0
        }
                                            
        for a in self.possible_agents:
            rewards.setdefault(a, 0.0)

        terminations: Dict[str, bool] = {a: False for a in self.possible_agents}
        truncations: Dict[str, bool] = {a: False for a in self.possible_agents}
        infos: Dict[str, dict] = {a: {} for a in self.possible_agents}

                                               
        current_positions = {a: self._player_pos[a] for a in self.possible_agents}
        proposed_positions: Dict[str, Coord] = dict(current_positions)
        move_wall_penalty: Dict[str, float] = {a: 0.0 for a in self.possible_agents}

        for a, act in actions.items():
            if a not in self.possible_agents:
                continue
            if act in (1, 2, 3, 4):
                new_pos, pen = self._try_move(a, act)
                proposed_positions[a] = new_pos
                move_wall_penalty[a] += pen

                                                           
        targets_to_agents: Dict[Coord, List[str]] = {}
        for a in self.possible_agents:
            targets_to_agents.setdefault(proposed_positions[a], []).append(a)

        for target, agents in targets_to_agents.items():
            if len(agents) >= 2:
                for a in agents:
                    proposed_positions[a] = current_positions[a]

                                                                 
        for a in self.possible_agents:
            target = proposed_positions[a]
            other = self.possible_agents[1 - self.possible_agents.index(a)]
            if proposed_positions[other] == current_positions[other] and target == current_positions[other]:
                proposed_positions[a] = current_positions[a]

        for a in self.possible_agents:
            self._player_pos[a] = proposed_positions[a]
            rewards[a] += move_wall_penalty[a]

        self._apply_bomb_escape_bonus(current_positions, rewards)
        self._apply_tile_effects(current_positions, rewards, terminations)

                                            
        for a, act in actions.items():
            if a not in self.possible_agents:
                continue
            if act == 5:
                rewards[a] += self._place_bomb(a)

                                                
        still_bombs: List[Bomb] = []
        for b in self.bombs:
            b.timer -= 1
            if b.timer <= 0:
                self._trigger_explosion_from_bomb(b)
            else:
                still_bombs.append(b)
        self.bombs = still_bombs

                                                                                    
                                             
        self._decrement_invincibility()

                   
        self._apply_explosion_damage(rewards, terminations)

                                                        
        self._refund_bomb_slots_from_expired_explosions()

                                                                                   
                                                                               
                                                                      
        no_bombs_left = all(self.bombs_available[a] <= 0 for a in self.possible_agents)
        no_active_bombs_or_fire = (len(self.bombs) == 0 and len(self.explosions) == 0)
        if no_bombs_left and no_active_bombs_or_fire:
            for a in self.possible_agents:
                terminations[a] = True
                rewards[a] -= self.DRAW_PENALTY

                                        
        alive = [a for a in self.possible_agents if self.hearts[a] > 0]
        if len(alive) == 1:
            winner = alive[0]
            loser = [a for a in self.possible_agents if a != winner][0]
            terminations[winner] = True
            terminations[loser] = True
        elif len(alive) == 0:
                                   
            for a in self.possible_agents:
                terminations[a] = True

                       
        for a in self.possible_agents:
            if self.hearts[a] <= 0:
                rewards[a] -= 100.0

        if any(terminations.values()):
                                      
            self._terminated = all(terminations.values())

        obs = self._get_observations()
                                                                     
        return obs, rewards, terminations, truncations, infos

    def render(self):
        return None

    def close(self):
        pass

