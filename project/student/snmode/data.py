import math
import sys

import numpy as np

POSE = "left.ee.pose"
VELOCITY = "left.commands.arm.ee.velocity"


def course_data(window):
    """Demo windows, goal, scales, dt and the number of loss() calls of the training."""
    from rbylearn.project import load_project
    from rbylearn.learning.data import load_dataset
    from rbylearn.learning.training import demo_split, vision_steps_for
    from rbylearn.preprocessing import Pipeline
    from rbylearn.preprocessing.steps import Normalize

    config = load_project(next((a for a in sys.argv[1:] if a.endswith(".yaml")), None))  # train.py's config
    steps = vision_steps_for(config["preprocessing"]["steps"], config["policy"]["input_features"])
    episodes = load_dataset(config["dataset"], features=config.get("dataset_features"))
    sources = [e["meta"].get("source_demo", i) for i, e in enumerate(episodes)]
    split = demo_split(sources, config["preprocessing"], config.get("training", {}).get("seed", 0), config["dataset"])
    pipeline = Pipeline.from_config(steps)
    train = pipeline.process_dataset([episodes[i] for i in split["training"]], fit=True)
    scales = {f: s.scale[f] for s in pipeline.steps if isinstance(s, Normalize) for f in s.scale}

    demos = []
    for e in train:
        jumps = np.flatnonzero(np.diff(e[POSE + ".timestamps"]) < 0)
        demos.append(e[POSE][:jumps[0] + 1 if len(jumps) else len(e[POSE])])
    goal = np.mean([d[-1] for d in demos], axis=0)
    goal[3:] /= np.linalg.norm(goal[3:])
    windows = np.concatenate([np.stack([d[k:k + window] for k in range(len(d) - window + 1)]) for d in demos])

    training = config.get("training", {})
    calls = training.get("epochs", 200) * math.ceil(sum(len(e[POSE]) for e in train) / training.get("batch_size", 256))
    return {"windows": windows.astype(np.float32), "goal": goal.astype(np.float32),
            "pos_scale": scales[POSE][:3].astype(np.float32), "vel_scale": scales[VELOCITY].astype(np.float32),
            "dt": config["policy"]["dt"], "calls": calls}
