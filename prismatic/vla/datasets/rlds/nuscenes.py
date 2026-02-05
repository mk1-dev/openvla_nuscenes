import tensorflow_datasets as tfds
import numpy as np
import tensorflow as tf

from prismatic.vla.datasets.rlds.rlds_dataset import register_rlds_dataset


@register_rlds_dataset("nuscenes_rl")
class NuScenesRLDS(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version("1.0.0")

    def _info(self):
        return tfds.core.DatasetInfo(
            builder=self,
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Sequence({
                    "observation": {
                        "image": tfds.features.Image(shape=(256, 256, 3)),
                    },
                    "action": tfds.features.Text(),
                    "reward": tfds.features.Scalar(dtype=np.float32),
                    "discount": tfds.features.Scalar(dtype=np.float32),
                    "is_first": tfds.features.Scalar(dtype=np.bool_),
                    "is_last": tfds.features.Scalar(dtype=np.bool_),
                    "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                    "language_instruction": tfds.features.Text(),
                }),
            }),
        )

    def _split_generators(self, dl_manager):
        return {
            "train": self._generate_examples("/path/to/nuscenes/episodes")
        }

    def _generate_examples(self, root):
        # 假设你已经把 nuScenes 处理成 episode 目录
        for episode_id in sorted(os.listdir(root)):
            steps = []
            episode_dir = os.path.join(root, episode_id)

            frames = sorted(os.listdir(episode_dir))
            for i, frame in enumerate(frames):
                image = tf.io.decode_jpeg(
                    tf.io.read_file(os.path.join(episode_dir, frame))
                )

                steps.append({
                    "observation": {
                        "image": image,
                    },
                    "action": "drive forward",  # ✅ action token
                    "reward": 0.0,
                    "discount": 1.0,
                    "is_first": i == 0,
                    "is_last": i == len(frames) - 1,
                    "is_terminal": i == len(frames) - 1,
                    "language_instruction": "Drive safely",
                })

            yield episode_id, {"steps": steps}
