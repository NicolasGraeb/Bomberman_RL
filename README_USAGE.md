# Bomberman RL — Instrukcja Techniczna

## Wymagania systemowe

- Python 3.10+
- CUDA-compatible GPU (opcjonalne, ale zalecane do treningu)
- ~4 GB RAM minimum, 8 GB zalecane

---

## Instalacja

```bash
# Sklonuj repozytorium
git clone <repo_url>
cd szeregi_projekt

# Stwórz wirtualne środowisko
python -m venv venv

# Aktywuj środowisko
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Zainstaluj zależności
pip install -r requirements.txt
```

> **Uwaga GPU:** Plik `requirements.txt` zawiera PyTorch z CUDA 12.8. Jeśli masz inną wersję CUDA lub chcesz CPU-only, zamień linijkę `torch` na odpowiednią wersję ze strony [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Uruchamianie

### Gra bez RL (Pygame, gracz vs bot losowy)

```bash
python main.py
```

Sterowanie: `WASD` — ruch, `SPACE` — bomba.

---

### Trening

#### DQN Self-Play

```bash
python -m bomber_rl.train_selfplay
```

Opcje:

| Flaga | Domyślna | Opis |
|-------|----------|------|
| `--timesteps` | `2_000_000` | Liczba kroków treningu |
| `--num_envs` | `4` | Równoległe środowiska |
| `--save` | `dqn_selfplay` | Prefix nazwy checkpointów |
| `--load` | _(brak)_ | Ścieżka do checkpointu do wznowienia |
| `--buffer_size` | `100_000` | Rozmiar replay buffer |
| `--batch_size` | `64` | Rozmiar batcha |
| `--learning_rate` | `1e-4` | Learning rate |
| `--frame_stack` | `4` | Liczba stackowanych klatek |
| `--save_freq` | `100_000` | Co ile kroków zapisać checkpoint |

Przykład z niestandardowymi parametrami:

```bash
python -m bomber_rl.train_selfplay --timesteps 5000000 --num_envs 8 --save moj_dqn --learning_rate 5e-5
```

Wznowienie treningu z checkpointu:

```bash
python -m bomber_rl.train_selfplay --load checkpoints/dqn_selfplay_1000000.zip --timesteps 2000000
```

---

#### QRDQN Self-Play (zalecany)

```bash
python -m bomber_rl.train_selfplay_qrdqn
```

Opcje:

| Flaga | Domyślna | Opis |
|-------|----------|------|
| `--timesteps` | `12_000_000` | Liczba kroków treningu |
| `--num_envs` | `8` | Równoległe środowiska |
| `--save` | `qrdqn_selfplay` | Prefix nazwy checkpointów |
| `--load` | _(brak)_ | Ścieżka do checkpointu |
| `--buffer_size` | `500_000` | Rozmiar replay buffer |
| `--batch_size` | `128` | Rozmiar batcha |
| `--learning_rate` | `5e-5` | Learning rate |
| `--n_quantiles` | `200` | Liczba kwantyli QRDQN |
| `--frame_stack` | `4` | Stackowanie klatek |
| `--save_freq` | `250_000` | Częstotliwość checkpointów |
| `--eval_freq` | `100_000` | Częstotliwość ewaluacji |
| `--eval_episodes` | `20` | Epizody na ewaluację |

Przykład:

```bash
python -m bomber_rl.train_selfplay_qrdqn --timesteps 12000000 --num_envs 8 --save qrdqn_v1
```

---

#### QRDQN Fine-Tuning (combat mode)

Wymaga wcześniej wytrenowanego modelu QRDQN.

```bash
python -m bomber_rl.train_finetune_combat_qrdqn --load checkpoints/qrdqn_selfplay_12000000.zip
```

Opcje:

| Flaga | Domyślna | Opis |
|-------|----------|------|
| `--load` | **wymagane** | Ścieżka do pretrenowanego QRDQN `.zip` |
| `--timesteps` | `6_000_000` | Kroki fine-tuningu |
| `--num_envs` | `8` | Równoległe środowiska |
| `--save` | `qrdqn_combat_ft` | Prefix checkpointów |
| `--learning_rate` | `2e-5` | Niższy LR dla fine-tuningu |
| `--step_penalty` | `0.005` | Dodatkowa kara za każdy krok |
| `--draw_penalty` | `20.0` | Kara za remis |

---

### Odtwarzanie / Oglądanie gry

#### AI vs AI (obaj gracze = jeden model)

```bash
python -m bomber_rl.play_full_game --model checkpoints/best_qrdqn/best_model.zip
```

Opcje:

| Flaga | Domyślna | Opis |
|-------|----------|------|
| `--model` | **wymagane** | Ścieżka do modelu `.zip` |
| `--algo` | `auto` | Algorytm: `dqn`, `qrdqn`, lub `auto` (wykrywa z pliku) |
| `--fps` | `15` | Prędkość odtwarzania |
| `--deterministic` | `False` | Deterministyczna polityka (greedy) |
| `--frame_stack` | `4` | Musi zgadzać się z treningiem |

```bash
# Wolniej + deterministycznie
python -m bomber_rl.play_full_game --model checkpoints/best_qrdqn/best_model.zip --fps 8 --deterministic
```

---

#### Człowiek vs AI

```bash
python -m bomber_rl.play_vs_model --model checkpoints/best_qrdqn/best_model.zip
```

Opcje:

| Flaga | Domyślna | Opis |
|-------|----------|------|
| `--model` | **wymagane** | Ścieżka do modelu `.zip` |
| `--human` | `player_0` | Który gracz to człowiek: `player_0` lub `player_1` |
| `--fps` | `15` | Prędkość gry |
| `--deterministic` | `False` | AI gra deterministycznie |

Sterowanie człowieka: `WASD` — ruch, `SPACE` — bomba.

```bash
# Człowiek jako drugi gracz (prawa strona)
python -m bomber_rl.play_vs_model --model checkpoints/best_qrdqn/best_model.zip --human player_1
```

---

## Monitorowanie treningu (TensorBoard)

```bash
tensorboard --logdir ./logs
```

Otwórz `http://localhost:6006` w przeglądarce. Dostępne metryki:

- `train/reward` — średnia nagroda
- `train/ep_len_mean` — średnia długość epizodu
- `train/exploration_rate` — aktualne epsilon
- `eval/mean_reward` — nagroda na ewaluacji (QRDQN)

---

## Struktura checkpointów

```
checkpoints/
├── best_qrdqn/
│   └── best_model.zip          # Najlepszy model QRDQN z ewaluacji
├── best_qrdqn_finetune/
│   └── best_model.zip          # Najlepszy combat fine-tune
├── eval_qrdqn/
│   └── evaluations.npz         # Dane ewaluacji QRDQN
├── eval_qrdqn_finetune/
│   └── evaluations.npz         # Dane ewaluacji fine-tune
├── qrdqn_selfplay_<N>.zip      # Checkpointy co N kroków
└── dqn_selfplay_<N>.zip        # Checkpointy DQN
```

---

## Typowy workflow treningowy

```bash
# 1. Trenuj QRDQN od zera (ok. 4-8h na GPU)
python -m bomber_rl.train_selfplay_qrdqn --timesteps 12000000 --save qrdqn_v1

# 2. Obejrzyj wynik
python -m bomber_rl.play_full_game --model checkpoints/best_qrdqn/best_model.zip

# 3. Fine-tune do walki
python -m bomber_rl.train_finetune_combat_qrdqn --load checkpoints/best_qrdqn/best_model.zip --timesteps 6000000

# 4. Zagraj przeciwko fine-tune'owi
python -m bomber_rl.play_vs_model --model checkpoints/best_qrdqn_finetune/best_model.zip
```
