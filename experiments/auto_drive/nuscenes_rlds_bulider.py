import os
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from nuscenes.nuscenes import NuScenes
from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from PIL import Image

CAM_NAMES = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

def discretize(x, bins, min_v, max_v):
    x = np.clip(x, min_v, max_v)
    return int((x - min_v) / (max_v - min_v) * (bins - 1))

class NuScenesRLDS(tfds.core.GeneratorBasedBuilder):
    """RLDS Dataset for nuScenes imitation learning."""

    VERSION = tfds.core.Version("1.0.0")

    def _info(self):
        return tfds.core.DatasetInfo(
            builder=self,
            description="nuScenes driving imitation dataset for OpenVLA",
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Sequence({
                    "observation/image": tfds.features.Image(),
                    "observation/cameras": tfds.features.Sequence(tfds.features.Image()),  
                    "action": tfds.features.Text(), 
                    "language_instruction": tfds.features.Text(),
                    "is_first": tf.bool,
                    "is_last": tf.bool,
                }),
            })
        )

    def _split_generators(self, dl_manager):
        return {
            "train": self._generate_examples()
        }

    def _generate_examples(self):
        nusc = NuScenes(version="v1.0-mini", dataroot=os.getenv("NUCENES_ROOT"), verbose=False)
        can_bus = NuScenesCanBus(os.getenv("NUCENES_ROOT"))

        sample_tokens = [s["token"] for s in nusc.scene]
        idx = 0

        for tok in sample_tokens:
            sample = nusc.get("sample", tok)
            images = []
            for cam in CAM_NAMES:
                data = nusc.get("sample_data", sample["data"][cam])
                img = Image.open(os.path.join(nusc.dataroot, data["file_name"]))
                images.append(np.array(img))

            msgs = can_bus.get_messages(sample["scene_token"], "vehicle_monitor")
            msg = min(msgs, key=lambda m: abs(m["utime"] - sample["timestamp"]))
            steer = msg.get("steering_angle", 0.0)
            acc = msg.get("acceleration", 0.0)

            steer_id = discretize(steer, 21, -1, 1)
            throttle_id = discretize(max(acc, 0), 11, 0, 3)
            brake_id = discretize(max(-acc, 0), 11, 0, 3)

            action_str = f"<STEER_{steer_id}> <THROTTLE_{throttle_id}> <BRAKE_{brake_id}>"

            yield idx, {
                "steps": [
                    {
                        "observation/image": images[0],
                        "observation/cameras": images,
                        "action": action_str,
                        "language_instruction": "Drive safely.",
                        "is_first": True,
                        "is_last": True,
                    }
                ]
            }
            idx += 1
