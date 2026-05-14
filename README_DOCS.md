# Bomberman RL — Dokumentacja Projektu

## Przegląd

Projekt implementuje grę **Bomberman 1v1** z agentami trenowanymi metodami **Reinforcement Learning** (RL) w trybie **self-play**. Obaj gracze uczą się jednocześnie, grając przeciwko sobie — ich wspólna polityka ewoluuje razem.

Stack technologiczny:
- **Silnik gry:** Pygame + custom environment (`bomber/env.py`)
- **RL framework:** [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) + [SB3-Contrib](https://sb3-contrib.readthedocs.io/)
- **Multi-agent:** [PettingZoo](https://pettingzoo.farama.org/) ParallelEnv
- **Algorytmy:** DQN, QRDQN

---

## Gra — Mechanika

### Plansza

- Rozmiar: **11 × 11** kafelków
- Kafelki: trawa (wolne pole), ściany (nieprzejezdne, losowo generowane)
- Obaj gracze spawnują w **przeciwległych rogach**

### Gracze

Każdy gracz posiada:
- **Serca (HP):** 2 punkty zdrowia (`MAX_HEARTS = 2`)
- **Bomby:** do 4 aktywnych jednocześnie (`MAX_BOMBS = 4`)
- **Nieśmiertelność:** 10 kroków po trafieniu (`INVINCIBLE_STEPS = 10`)

### Bomby

- Gracz kładzie bombę na swojej pozycji (akcja 5)
- Bomba wybucha po **20 krokach** (`BOMB_TIMER_STEPS = 20`)
- Eksplozja ma fazę animacji: EXPLOSION_1 → EXPLOSION_2 → EXPLOSION_3 (3 kroki, `EXP_PHASE_STEPS = 3`)
- Zasięg eksplozji: linia prosto od bomby we wszystkich 4 kierunkach, aż do ściany
- Trafienie przez eksplozję: −1 serce

### Tempo gry

- Gracz może ruszać się co **3 kroki silnika** (`PLAYER_MOVE_INTERVAL = 3`)
- 1 krok silnika = 1 wywołanie `step()` w środowisku RL
- Limit epizodu: **400 kroków** (`MAX_STEPS = 400`)

### Obiekty na planszy

| Obiekt | Efekt |
|--------|-------|
| **Moneta** | +5 nagrody za zebranie, regeneruje się |
| **Kolce** | −1 serce przy wejściu |
| Maksymalnie 2 kolce na planszy (`MAX_SPIKES = 2`) | |

### Warunek końca gry

- Jeden gracz traci oba serca → drugi wygrywa
- Obaj tracą serca jednocześnie → **remis**
- Upłynie `MAX_STEPS = 400` kroków → remis (truncation)

---

## Środowisko RL

### Typ środowiska

**PettingZoo `ParallelEnv`** — obaj agenci działają jednocześnie w każdym kroku, każdy ma własną obserwację i nagrodę.

### Obserwacja (Observation Space)

Kształt: **(11 × 11 × 9)** — tensor uint8, 9 kanałów dla każdego agenta.

| Kanał | Co zawiera | Wartości |
|-------|------------|---------|
| 0 | Ściany | 0 lub 255 |
| 1 | Bomby (fuse timer) | 0–255 (255 = właśnie położona, maleje) |
| 2 | Aktywny ogień eksplozji | 0 lub 255 |
| 3 | Monety | 0 lub 255 |
| 4 | Kolce | 0 lub 255 |
| 5 | Własna pozycja | 0 lub 255 |
| 6 | Pozycja wroga | 0 lub 255 |
| 7 | Własne serca (cała płaszczyzna) | 0–255 |
| 8 | Dostępne bomby (cała płaszczyzna) | 0–255 |

Obserwacja jest **z perspektywy gracza** — kanał 5 to zawsze "ja", kanał 6 to zawsze "wróg". Dla każdego agenta perspektywa jest jego własna.

Podczas treningu stosowany jest **frame stack = 4** — agent widzi 4 ostatnie klatki, co daje mu informację o ruchu (np. trajektoria wroga, animacja eksplozji).

### Przestrzeń akcji (Action Space)

Dyskretna, 6 akcji:

| ID | Akcja |
|----|-------|
| 0 | Nic (no-op) |
| 1 | Góra |
| 2 | Dół |
| 3 | Lewo |
| 4 | Prawo |
| 5 | Połóż bombę |

---

## System Nagród i Kar

Nagrody kształtują zachowanie agenta. Projekt stosuje **gęste nagrody** (dense reward shaping) — agent dostaje sygnał nie tylko za wygraną, ale za każde taktycznie dobre zagranie.

### Zdarzenia bojowe

| Zdarzenie | Nagroda |
|-----------|---------|
| Zabicie wroga (ostatni cios) | **+100.0** |
| Trafienie wroga eksplozją | **+20.0** |
| Trafienie samego siebie | **−8.0** |
| Śmierć od własnej bomby | **−30.0** |

### Bomby — nagrody za taktykę

| Zdarzenie | Nagroda |
|-----------|---------|
| Legalne położenie bomby | **+0.2** |
| Bomba bezpośrednio zagraża wrogowi | **+3.5** |
| Bomba jest blisko wroga | **+1.5** |
| Bomba blokuje wroga (0–1 wyjść) | **+12.0** |
| Bomba bez drogi ucieczki dla siebie | **−24.0** |

Logika "zagrożenia": środowisko sprawdza Manhattan distance bomby od wroga i liczbę dostępnych wyjść wroga po eksplozji.

### Ucieczka

| Zdarzenie | Nagroda |
|-----------|---------|
| Oddalenie od niebezpiecznej bomby (bomb near enemy escape) | **+8.0** |

Nagroda aktywuje się gdy agent jest blisko cudzej bomby i zwiększa dystans do niej.

### Ruch

| Zdarzenie | Nagroda |
|-----------|---------|
| Legalny ruch (zmiana pozycji) | **+0.02** |
| Zbliżanie się do wroga | **+0.035** |
| Oddalanie się od wroga | **−0.01** |
| Próba ruchu w ścianę | **−0.1** |

### Obiekty

| Zdarzenie | Nagroda |
|-----------|---------|
| Zebranie monety | **+5.0** |

### Kary końca gry

| Zdarzenie | Kara |
|-----------|------|
| Remis (obaj martwi lub brak aktywności) | **−20.0** |
| Truncation (MAX_STEPS wyczerpany) | **−20.0** |
| Przegrana (śmierć) | **−100.0** |

### Krok bazowy

Każdy krok gdy agent żyje: **−0.01** — minimalna kara popychająca agenta do szybkiego rozstrzygania gry.

---

## Architektura sieci neuronowej

### Custom CNN — `SmallBomberCNN`

Wszystkie algorytmy (DQN i QRDQN) używają tej samej sieci konwolucyjnej:

```
Wejście: (batch, channels*frame_stack, 11, 11)
     ↓
Conv2d(n_input, 32, kernel=3, padding=1) → ReLU → MaxPool2d(2)
     ↓
Conv2d(32, 64, kernel=3, padding=1) → ReLU
     ↓
Conv2d(64, 64, kernel=3, padding=1) → ReLU
     ↓
Flatten
     ↓
Linear(256) → ReLU
     ↓
Linear(512) → ReLU  ← features_dim
     ↓
[Głowica Q-value zależna od algorytmu]
```

Sieć przetwarza przestrzenną planszę 11×11 z 9 kanałami (×4 frame_stack = 36 kanałów wejściowych).

---

## Algorytmy RL

### 1. DQN (Deep Q-Network)

**Typ:** Value-based, off-policy  
**Biblioteka:** `stable_baselines3.DQN`

**Zasada działania:**
- Agent uczy się funkcji Q(s, a) — wartości każdej akcji w danym stanie
- Wybiera akcję z najwyższą wartością Q (z epsilon-greedy exploration)
- Używa **replay buffer** — przechowuje (s, a, r, s') i losuje minibatche
- **Target network** — zamrożona kopia sieci aktualizowana co N kroków (zapobiega niestabilności)

**Kluczowe hiperparametry:**

| Parametr | Wartość | Znaczenie |
|----------|---------|-----------|
| `timesteps` | 2 000 000 | Całkowity czas treningu |
| `buffer_size` | 100 000 | Pojemność replay buffer |
| `learning_starts` | 10 000 | Kroki "rozgrzewki" przed updateami |
| `batch_size` | 64 | Próbki per update |
| `train_freq` | 4 | Update co 4 kroki |
| `target_update_interval` | 1 000 | Hard copy target network co 1k kroków |
| `learning_rate` | 1e-4 | LR optymalizatora Adam |
| `exploration_fraction` | 0.3 | Przez 30% treningu epsilon maleje |
| `exploration_final_eps` | 0.05 | Finalne epsilon (5% losowych akcji) |
| `gamma` | 0.99 | Discount factor |
| `num_envs` | 4 | Równoległe środowiska |
| `frame_stack` | 4 | Historia klatek |

---

### 2. QRDQN (Quantile Regression DQN)

**Typ:** Distributional RL, value-based, off-policy  
**Biblioteka:** `sb3_contrib.QRDQN`

**Dlaczego QRDQN a nie DQN?**

Standardowy DQN estymuje **oczekiwaną** wartość Q(s,a). QRDQN zamiast jednej liczby estymuje **pełny rozkład** zwrotów — N kwantyli rozkładu Q. Pozwala to na:
- Lepszą reprezentację niepewności (środowisko gry jest stochastyczne — bomby, kolce)
- Bardziej stabilny trening w obecności asymetrycznych rozkładów nagród
- Odporność na rzadkie duże nagrody (np. KILL_REWARD = 100.0)

**Zasada działania:**
- Sieć ma N głowic, każda estymuje jeden kwantyl τ ∈ [0, 1] rozkładu Q
- Strata: **Quantile Huber Loss** (asymetryczna, odporniejsza niż MSE)
- Akcja wybierana przez: argmax nad średnią kwantyli

**Kluczowe hiperparametry:**

| Parametr | Wartość | Znaczenie |
|----------|---------|-----------|
| `timesteps` | 12 000 000 | 6× więcej niż DQN (distributional wymaga więcej) |
| `buffer_size` | 500 000 | 5× większy buffer |
| `learning_starts` | 30 000 | Dłuższa rozgrzewka |
| `batch_size` | 128 | Większe batche |
| `train_freq` | 2 | Częstsze updaty |
| `gradient_steps` | 2 | 2 gradienty per krok |
| `target_update_interval` | 2 500 | Rzadsze hard updates |
| `learning_rate` | 5e-5 | Niższy LR (bardziej konserwatywny) |
| `n_quantiles` | 200 | 200 kwantyli rozkładu Q |
| `exploration_final_eps` | 0.03 | Niższa finalna eksploracja |
| `num_envs` | 8 | Więcej równoległych środowisk |
| `eval_freq` | 100 000 | Ewaluacja co 100k kroków |
| `eval_episodes` | 20 | Epizody per ewaluacja |

---

### 3. QRDQN Combat Fine-Tuning

**Cel:** Doszczegółowić pretrenowany model QRDQN by agresywniej dążył do zabicia wroga, kosztem innych strategii (eksploracja, monety).

**Metoda:**
- Załadowanie wag z pretrenowanego QRDQN
- **Zerowanie nagród pozawalki** — agent nie dostaje sygnału za monety, eksplorację, zbliżanie się, ruchy
- **Obniżony learning rate** (2e-5 zamiast 5e-5) — fine-tuning nie wymazuje nauczonych reprezentacji
- **Dodatkowa kara za każdy krok** (`step_penalty = 0.005`) — agresywne parcie do końca gry

**Zmodyfikowany profil nagród:**

| Nagroda | Wartość treningowa | Wartość fine-tune |
|---------|-------------------|------------------|
| Zabicie wroga | 100.0 | **100.0** (zachowana) |
| Trafienie wroga | 20.0 | **20.0** (zachowana) |
| Moneta | 5.0 | **0.0** (wyzerowana) |
| Bomba zagraża wrogowi | 3.5 | **0.0** (wyzerowana) |
| Ruch legalny | 0.02 | **0.0** (wyzerowana) |
| Pościg za wrogiem | 0.035 | **0.0** (wyzerowana) |
| Bomba blokuje wroga | 12.0 | **0.0** (wyzerowana) |
| Samobójstwo | −30.0 | **−30.0** (zachowana) |
| Remis | −20.0 | **−20.0** (zachowana) |
| Każdy krok | −0.01 | **−0.01 − 0.005** |

Implementacja jako **monkey-patch** na metodzie `step()` środowiska — zewnętrzny wrapper dodający karę krokową bez modyfikacji oryginalnego środowiska.

---

## Mechanizm Self-Play

Obaj gracze uczą się jednocześnie, grając **jeden przeciwko drugiemu**, ale dzieląc **wspólne wagi sieci** (parametry policy są identyczne dla obu).

Implementacja:
1. PettingZoo ParallelEnv → daje obserwacje i zbiera akcje od obu agentów jednocześnie
2. Środowisko jest konwertowane na VecEnv (Stable-Baselines3 format)
3. Obserwacje obu agentów są przeplatane i podawane do jednego modelu
4. Nagrody obliczane niezależnie z perspektywy każdego agenta

Konsekwencje:
- Model uczy się grać jako **obaj** gracze jednocześnie
- "Wróg" agenta to zawsze poprzednia wersja tej samej polityki → **arms race**
- Im lepszy model, tym trudniejszy opponent → samoulepszający się trening

---

## Wrappers pipeline

```
BombermanParallelEnv (PettingZoo)
         ↓
  pettingzoo_env_to_vec_env()   ← konwersja multi-agent → VecEnv
         ↓
  VecFrameStack(n_stack=4)      ← stackuje 4 ostatnie klatki
         ↓
  VecTransposeImage()           ← permutacja (H,W,C) → (C,H,W) dla CNN
         ↓
     DQN / QRDQN
```

---

## Struktura plików

```
szeregi_projekt/
├── bomber/
│   ├── constants.py            # Stałe gry (rozmiary, timery, wartości tile'i)
│   ├── env.py                  # BomberTestEnv — silnik gry (Pygame)
│   └── models.py               # Dataclassy: Bomb, Explosion, Player
├── bomber_rl/
│   ├── bomber_parallel_env.py  # BombermanParallelEnv — środowisko RL (PettingZoo)
│   ├── train_selfplay.py       # Trening DQN
│   ├── train_selfplay_qrdqn.py # Trening QRDQN
│   ├── train_finetune_combat_qrdqn.py  # Fine-tuning QRDQN (combat)
│   ├── play_full_game.py       # Oglądanie AI vs AI
│   └── play_vs_model.py        # Człowiek vs AI
├── assets/                     # Sprite'y i grafiki gry
├── checkpoints/                # Zapisane modele i ewaluacje
├── main.py                     # Gra Pygame bez RL
└── requirements.txt
```

---

## Porównanie algorytmów

| Cecha | DQN | QRDQN | QRDQN Fine-tune |
|-------|-----|-------|-----------------|
| Czas treningu | ~1–2h GPU | ~6–10h GPU | ~3–5h GPU |
| Timesteps | 2M | 12M | 6M (od checkpointu) |
| Replay buffer | 100K | 500K | 500K |
| Reprezentacja Q | Skalarna | Rozkład (200 kwantyli) | Rozkład |
| Stabilność | Umiarkowana | Wysoka | Wysoka |
| Styl gry | Ogólny | Zbalansowany | Agresywny/bojowy |
| Użycie GPU VRAM | ~2 GB | ~3–4 GB | ~3–4 GB |

**Zalecana kolejność:** Trenuj QRDQN od zera → fine-tune do walki → graj.
