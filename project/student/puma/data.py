import sys

import numpy as np

POSE = "left.ee.pose"
VELOCITY = "left.commands.arm.ee.velocity"
GRIPPER = "left.commands.gripper"


def course_data(window_size):
    """Demo windows (pose + gripper), goal and normalisation scales, from the course's preprocessing."""
    from rbylearn.learning.data import load_dataset
    from rbylearn.learning.training import demo_split, vision_steps_for
    from rbylearn.preprocessing import Pipeline
    from rbylearn.preprocessing.steps import Normalize
    from rbylearn.project import load_project

    config = load_project(next((a for a in sys.argv[1:] if a.endswith(".yaml")), None))  # train.py's config
    steps = vision_steps_for(config["preprocessing"]["steps"], config["policy"]["input_features"])
    episodes = load_dataset(config["dataset"], features=config.get("dataset_features"))
    sources = [e["meta"].get("source_demo", i) for i, e in enumerate(episodes)]
    split = demo_split(sources, config["preprocessing"], config.get("training", {}).get("seed", 0), config["dataset"])
    pipeline = Pipeline.from_config(steps)
    train = pipeline.process_dataset([episodes[i] for i in split["training"]], fit=True)
    scales = {f: s.scale[f] for s in pipeline.steps if isinstance(s, Normalize) for f in s.scale}

    demos, grippers = [], []
    for e in train:
        jumps = np.flatnonzero(np.diff(e[POSE + ".timestamps"]) < 0)
        end = jumps[0] + 1 if len(jumps) else len(e[POSE])
        demos.append(e[POSE][:end])
        grippers.append(e[GRIPPER][:end])

    goal = np.mean([d[-1] for d in demos], axis=0)
    goal[3:] /= np.linalg.norm(goal[3:])

    demos = [np.concatenate([d, g], axis=1) for d, g in zip(demos, grippers)]
    length = max(len(d) for d in demos)
    padded = [np.concatenate([d, np.repeat(d[-1:], length + window_size - 1 - len(d), axis=0)]) for d in demos]
    windows = np.stack([np.stack([p[k:k + window_size].T for k in range(length)]) for p in padded])

    return {"demonstrations_train": windows.astype(np.float32), "goal": goal.astype(np.float32),
            "pos_scale": scales[POSE][:3].astype(np.float32), "vel_scale": scales[VELOCITY].astype(np.float32),
            "dt": config["policy"]["dt"]}
