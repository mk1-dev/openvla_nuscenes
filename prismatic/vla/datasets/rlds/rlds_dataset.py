# prismatic/vla/datasets/rlds/rlds_dataset.py

RLDS_DATASETS = {}

def register_rlds_dataset(name):
    def decorator(cls):
        RLDS_DATASETS[name] = cls
        return cls
    return decorator
