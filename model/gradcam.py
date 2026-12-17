"""Grad-CAM (Selvaraju et al., 2017, https://arxiv.org/abs/1610.02391).

The heatmap shows which regions raised the defect score. It explains the model's
behaviour; it does not prove that a defect exists there.
"""

import keras
import numpy as np
import tensorflow as tf
from PIL import Image

from model.cnn_model import FEATURE_LAYER, OUTPUT_LAYER


class GradCam:
    def __init__(self, model: keras.Model):
        # The gradient of a saturated sigmoid vanishes, so we explain the score before it.
        output = model.get_layer(OUTPUT_LAYER)
        self._model = keras.Model(
            model.input, [model.get_layer(FEATURE_LAYER).output, output.input, output.output]
        )

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (heatmap in [0, 1], P(defective)) for one (H, W, 3) image.

        The heatmap is all zeros when no region argues for a defect.
        """
        batch = tf.convert_to_tensor(image[None], dtype=tf.float32)
        with tf.GradientTape() as tape:
            # Without this, a model with a fully frozen backbone records no gradient.
            tape.watch(batch)
            features, logit, probability = self._model(batch, training=False)
        gradients = tape.gradient(logit, features)
        if gradients is None:
            raise RuntimeError("Grad-CAM found no gradient between the features and the output.")
        weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        heatmap = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
        peak = float(heatmap.max())
        if not np.isfinite(peak) or peak <= 0:
            return np.zeros_like(heatmap), float(probability[0, 0])
        return heatmap / peak, float(probability[0, 0])


# Dark blue, blue, cyan, yellow, red: positions and RGB values.
_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_COLOURS = np.array([[0, 0, 96], [0, 80, 255], [0, 230, 230], [255, 230, 0], [220, 0, 0]], float)


def colourise(heatmap: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to RGB uint8, working in floats so nothing can overflow."""
    values = np.clip(heatmap, 0, 1)
    channels = [np.interp(values, _STOPS, _COLOURS[:, c]) for c in range(3)]
    return np.stack(channels, axis=-1).round().astype(np.uint8)


def render(image: Image.Image, heatmap: np.ndarray, max_side: int = 640) -> dict[str, Image.Image]:
    """Return the original, heatmap, overlay and side-by-side images, keeping proportions."""
    original = image.convert("RGB")
    original.thumbnail((max_side, max_side))
    scaled = Image.fromarray(heatmap.astype(np.float32)).resize(
        original.size, Image.Resampling.BICUBIC
    )
    values = np.clip(np.asarray(scaled), 0, 1)
    colour = colourise(values)
    # Opacity follows the heat, so regions without influence stay readable.
    alpha = (0.6 * values)[..., None]
    blended = np.asarray(original, float) * (1 - alpha) + colour * alpha
    overlay = Image.fromarray(blended.round().astype(np.uint8))
    heat = Image.fromarray(colour)
    width, height = original.size
    comparison = Image.new("RGB", (width * 3 + 16, height), "white")
    for i, panel in enumerate((original, heat, overlay)):
        comparison.paste(panel, (i * (width + 8), 0))
    return {"original": original, "heatmap": heat, "overlay": overlay, "comparison": comparison}
