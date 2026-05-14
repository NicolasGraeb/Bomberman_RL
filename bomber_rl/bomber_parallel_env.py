from __future__ import annotations

from collections import deque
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

    Observation: 11x11x9 uint8
      channel 0: walls (0/255)
      channel 1: bomb fuse (0..255); high = just placed, low = about to explode
      channel 2: active fire (0/255)
      channel 3: coin marker (0/255)
      channel 4: spikes marker (0/255)
      channel 5: own position marker (0/255)
      channel 6: enemy position marker (0/255)
      channel 7: own hearts as global plane (0..255)
      channel 8: own bombs as global plane (0..255)
    """

    metadata = {"render_modes": []}

    GRID_SIZE = 11
    BOMB_TIMER_STEPS = 20
    EXP_PHASE_STEPS = 3
    INVINCIBLE_STEPS = 10
    MAX_HEARTS = 2
    MAX_BOMBS = 4
    MAX_SPIKES = 2
    DRAW_PENALTY = 30.0
    COIN_REWARD = 2.0
    KILL_REWARD = 100.0
    HIT_REWARD = 20.0
    SELF_HIT_PENALTY = 8.0
    SUICIDE_PENALTY = 30.0
    BOMB_NEAR_ENEMY_RADIUS = 3
    BOMB_LEGAL_PLACE_REWARD = 0.2
    BOMB_THREATENS_ENEMY_REWARD = 5.0
    BOMB_NEAR_ENEMY_PLACE_REWARD = 2.0
    BOMB_NEAR_ENEMY_ESCAPE_REWARD = 4.0
    CORNER_BOMB_REWARD = 14.0
    MOVE_REWARD = 0.02
    UNSAFE_BOMB_PENALTY = 20.0
    MAX_STEPS = 400
    REWARD_SCALE = 1.0
    PURSUIT_REWARD = 0.05
    RETREAT_PENALTY = 0.02

                   
                                                          
    ACTIONS = 6

                                  
    WALL = 1
    BOMB = 3
    FIRE_1 = 5
    FIRE_2 = 6
    FIRE_3 = 7
    COIN = 8
    SPIKES = 9

    def __init__(self, seed: int | None = None, render_mode=None, dummy_opponent: bool = False):
        super().__init__()
        self.possible_agents = ["player_0", "player_1"]
        self.agents = self.possible_agents.copy()

        self._rng = np.random.default_rng(seed)
        self.render_mode = render_mode
        self.dummy_opponent = dummy_opponent

        self.observation_spaces: Dict[str, spaces.Space] = {
                                                                                    
                                                                                                     
            a: spaces.Box(
                low=0,
                high=255,
                shape=(self.GRID_SIZE, self.GRID_SIZE, 9),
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
        corner_spawns: List[Coord] = [
            (1, 2),  # top-left
            (1, 8),  # top-right
            (9, 2),  # bottom-left
            (9, 8),  # bottom-right
        ]
        idx = self._rng.choice(len(corner_spawns), size=2, replace=False)
        p0 = corner_spawns[int(idx[0])]
        p1 = corner_spawns[int(idx[1])]
        return {"player_0": p0, "player_1": p1}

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
        g = self.GRID_SIZE
        candidates: List[Coord] = []
        edge_candidates: List[Coord] = []
        occupied = set(self._spawn_positions().values())
        for y in range(1, g - 1):
            for x in range(1, g - 1):
                if self._static[y, x] != 0:
                    continue
                if (y, x) in occupied:
                    continue
                c = (y, x)
                candidates.append(c)
                if y == 1 or y == g - 2 or x == 1 or x == g - 2:
                    edge_candidates.append(c)

        want_coin = 0 if self.dummy_opponent else 1
        if len(candidates) < want_coin + self.MAX_SPIKES or len(edge_candidates) < self.MAX_SPIKES:
            return

        self._rng.shuffle(candidates)
        if want_coin:
            self.coin_pos = candidates[0]
            used: set[Coord] = {self.coin_pos}
        else:
            self.coin_pos = None
            used = set()

        spike_choices = [c for c in edge_candidates if c not in used]
        if len(spike_choices) < self.MAX_SPIKES:
            return
        self._rng.shuffle(spike_choices)
        self.spike_positions = set(spike_choices[: self.MAX_SPIKES])

    def _get_observations(self) -> Dict[str, np.ndarray]:
        g = self.GRID_SIZE
        obs: Dict[str, np.ndarray] = {}

                                                                                  
        ch0_walls = np.where(self._static == self.WALL, 1.0, 0.0).astype(np.float32)
        ch1_bombs = np.zeros((g, g), dtype=np.float32)
        ch2_fire = np.zeros((g, g), dtype=np.float32)
        ch3_coin = np.zeros((g, g), dtype=np.float32)
        ch4_spikes = np.zeros((g, g), dtype=np.float32)

        for ex in self.explosions:
            for (y, x) in ex.cells:
                ch2_fire[y, x] = 1.0

        for b in self.bombs:
            y, x = b.pos
            ch1_bombs[y, x] = b.timer / self.BOMB_TIMER_STEPS

        if self.coin_pos is not None:
            cy, cx = self.coin_pos
            ch3_coin[cy, cx] = 1.0
        for sy, sx in self.spike_positions:
            ch4_spikes[sy, sx] = 1.0

        for agent in self.possible_agents:
            ch5_me = np.zeros((g, g), dtype=np.float32)
            ch6_enemy = np.zeros((g, g), dtype=np.float32)
            ch7_hearts = np.full(
                (g, g),
                fill_value=(self.hearts[agent] / max(1, self.MAX_HEARTS)),
                dtype=np.float32,
            )
            ch8_bombs = np.full(
                (g, g),
                fill_value=(self.bombs_available[agent] / max(1, self.MAX_BOMBS)),
                dtype=np.float32,
            )
            if self.hearts[agent] > 0:
                y, x = self._player_pos[agent]
                ch5_me[y, x] = 1.0
            enemy = self.possible_agents[1 - self.possible_agents.index(agent)]
            if self.hearts[enemy] > 0:
                ey, ex = self._player_pos[enemy]
                ch6_enemy[ey, ex] = 1.0

            obs_stack = np.stack(
                [
                    ch0_walls,
                    ch1_bombs,
                    ch2_fire,
                    ch3_coin,
                    ch4_spikes,
                    ch5_me,
                    ch6_enemy,
                    ch7_hearts,
                    ch8_bombs,
                ],
                axis=-1,
            )
            obs[agent] = np.clip(obs_stack * 255.0, 0, 255).astype(np.uint8)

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

    def _count_enemy_free_exits(self, enemy: str, blocker: str) -> int:
        y, x = self._player_pos[enemy]
        blocker_pos = self._player_pos[blocker]
        count = 0
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < self.GRID_SIZE and 0 <= nx < self.GRID_SIZE):
                continue
            if self._is_wall(ny, nx):
                continue
            if (ny, nx) == blocker_pos:
                continue
            if self._is_occupied_by_bomb((ny, nx)):
                continue
            count += 1
        return count

    def _explosion_cells_from_bomb_pos(self, pos: Coord) -> set[Coord]:
        y, x = pos
        cells: set[Coord] = set()
        for cy, cx in ((y, x), (y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if self._is_wall(cy, cx):
                continue
            cells.add((cy, cx))
        return cells

    def _enemy_in_or_orthogonal_to_blast(self, enemy_pos: Coord, blast: set[Coord]) -> bool:
        if enemy_pos in blast:
            return True
        y, x = enemy_pos
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if (ny, nx) in blast:
                return True
        return False

    def _can_reach_safety_outside_blast(
        self,
        agent: str,
        start: Coord,
        blast: set[Coord],
    ) -> bool:
        """
        True if the agent can reach a cell not in the blast in time (walls, other
        bombs). The opponent is not treated as a fixed obstacle (they move in self-play).
        """
        q: deque[Tuple[Coord, int]] = deque([(start, 0)])
        seen: set[Coord] = {start}
        g = self.GRID_SIZE

        while q:
            (y, x), d = q.popleft()
            if d > self.BOMB_TIMER_STEPS:
                continue
            if (y, x) not in blast and not self._is_wall(y, x):
                return True
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if not (0 <= ny < g and 0 <= nx < g):
                    continue
                if self._is_wall(ny, nx):
                    continue
                npos = (ny, nx)
                if npos in seen:
                    continue
                if self._is_occupied_by_bomb(npos):
                    continue
                seen.add(npos)
                q.append((npos, d + 1))
        return False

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

                                                           
        return (ny, nx), self.MOVE_REWARD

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

        reward = self.BOMB_LEGAL_PLACE_REWARD
        blast = self._explosion_cells_from_bomb_pos(pos)
        if self.hearts[other] > 0 and enemy_pos in blast:
            reward += self.BOMB_THREATENS_ENEMY_REWARD
        elif self._manhattan_distance(pos, enemy_pos) <= self.BOMB_NEAR_ENEMY_RADIUS:
            reward += self.BOMB_NEAR_ENEMY_PLACE_REWARD

        if self.hearts[other] > 0 and self._enemy_in_or_orthogonal_to_blast(enemy_pos, blast):
            enemy_exits = self._count_enemy_free_exits(other, agent)
            if enemy_exits == 0:
                reward += self.CORNER_BOMB_REWARD
            elif enemy_exits == 1:
                reward += self.CORNER_BOMB_REWARD * 0.5

        if not self._can_reach_safety_outside_blast(agent, pos, blast):
            reward -= self.UNSAFE_BOMB_PENALTY

        if self._manhattan_distance(pos, enemy_pos) <= self.BOMB_NEAR_ENEMY_RADIUS:
            self._escape_bonus_candidates[agent] = pos
        else:
            self._escape_bonus_candidates[agent] = None
        return reward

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
                        for a in self.possible_agents:
                            terminations[a] = True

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
                if attacker is not None:
                    rewards[attacker] += self.HIT_REWARD
                if self.hearts[agent] <= 0 and attacker is not None:
                    rewards[attacker] += self.KILL_REWARD

                                                                                                  
        if any(self.hearts[a] <= 0 for a in self.possible_agents):
            for a in self.possible_agents:
                terminations[a] = True

    def _advance_explosion_phases(self) -> None:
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
            # phase 3 done: explosion removed, bomb slot NOT refunded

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
            infos = {
                a: {
                    "hearts": self.hearts.get(a, 0),
                    "bombs": self.bombs_available.get(a, 0),
                    "pos": self._player_pos.get(a, (-1, -1)),
                }
                for a in self.possible_agents
            }
            scaled_rewards = {a: r * self.REWARD_SCALE for a, r in rewards.items()}
            return obs, scaled_rewards, terminations, truncations, infos

        self._step_count += 1
        if self.dummy_opponent:
            actions["player_1"] = 0

                                             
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
            other = self.possible_agents[1 - self.possible_agents.index(a)]
            if self.hearts[a] <= 0 or self.hearts[other] <= 0:
                continue
            dist_before = self._manhattan_distance(current_positions[a], current_positions[other])
            dist_after = self._manhattan_distance(proposed_positions[a], proposed_positions[other])
            if dist_after < dist_before:
                rewards[a] += self.PURSUIT_REWARD
            elif dist_after > dist_before:
                rewards[a] -= self.RETREAT_PENALTY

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

                                                        
        self._advance_explosion_phases()

                                                                                   
                                                                               
                                                                      
        no_bombs_left = all(self.bombs_available[a] <= 0 for a in self.possible_agents)
        no_active_bombs_or_fire = (len(self.bombs) == 0 and len(self.explosions) == 0)
        if no_bombs_left and no_active_bombs_or_fire:
            for a in self.possible_agents:
                terminations[a] = True
                rewards[a] -= self.DRAW_PENALTY

        if self._step_count >= self.MAX_STEPS and not any(terminations.values()):
            for a in self.possible_agents:
                truncations[a] = True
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

        if any(terminations.values()) or any(truncations.values()):
            self._terminated = all(terminations.values()) or all(truncations.values())

        for a in self.possible_agents:
            infos[a] = {
                "hearts": self.hearts[a],
                "bombs": self.bombs_available[a],
                "pos": self._player_pos[a],
            }

        obs = self._get_observations()
        scaled_rewards = {a: r * self.REWARD_SCALE for a, r in rewards.items()}
        return obs, scaled_rewards, terminations, truncations, infos

    def render(self):
        return None

    def close(self):
        pass

