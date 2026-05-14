from stable_baselines3 import DQN

try:
    from sb3_contrib import QRDQN
except ImportError:
    QRDQN = None


def load_sb3_model(model_path: str, algo: str = "auto", device: str = "cpu"):
    if model_path.endswith(".zip"):
        model_path = model_path[:-4]

    if algo == "dqn":
        return DQN.load(model_path, device=device)
    if algo == "qrdqn":
        if QRDQN is None:
            raise ImportError("QRDQN requested but sb3-contrib is not installed. Run: pip install sb3-contrib")
        return QRDQN.load(model_path, device=device)

    load_errors = []
    if QRDQN is not None:
        try:
            model = QRDQN.load(model_path, device=device)
            print("Loaded model as QRDQN")
            return model
        except Exception as exc:
            load_errors.append(f"QRDQN load failed: {exc}")

    try:
        model = DQN.load(model_path, device=device)
        print("Loaded model as DQN")
        return model
    except Exception as exc:
        load_errors.append(f"DQN load failed: {exc}")
        raise RuntimeError("Could not load model as QRDQN or DQN:\n" + "\n".join(load_errors)) from exc
