import keras
import numpy as np
import pytest
from PIL import Image

from model.cnn_model import FEATURE_LAYER, OUTPUT_LAYER
from model.gradcam import GradCam, colourise, render


@pytest.fixture(scope="module")
def saved_model(model_dir):
    """A model read back from disk, because that is where the old versions failed."""
    return keras.models.load_model(model_dir / "quality_model.keras", compile=False)


def test_heatmap_from_a_saved_model(saved_model):
    image = np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8)
    heatmap, score = GradCam(saved_model)(image)
    assert heatmap.shape == (6, 6)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0
    assert heatmap.max() in (0, 1)
    expected = float(saved_model(image[None].astype("float32"), training=False)[0, 0])
    assert score == pytest.approx(expected, abs=1e-4)


def test_heatmap_finds_the_region_that_drives_the_score():
    """A network that only reacts to brightness must point at the bright corner."""
    inputs = keras.Input((96, 96, 3))
    features = keras.layers.AveragePooling2D(32, name=FEATURE_LAYER)(inputs)
    pooled = keras.layers.GlobalAveragePooling2D()(features)
    logit = keras.layers.Dense(1, kernel_initializer="ones")(pooled)
    outputs = keras.layers.Activation("sigmoid", name=OUTPUT_LAYER)(logit)
    image = np.zeros((96, 96, 3), np.uint8)
    image[64:, :32] = 200
    heatmap, _ = GradCam(keras.Model(inputs, outputs))(image)
    assert np.unravel_index(heatmap.argmax(), heatmap.shape) == (2, 0)


def test_colour_scale_never_restarts():
    """Version 2 overflowed 8-bit integers, so half-strength looked like zero."""
    colours = colourise(np.linspace(0, 1, 256)).astype(int)
    assert np.abs(np.diff(colours, axis=0)).max() < 10
    assert len(np.unique(colours, axis=0)) > 200


def test_render_keeps_proportions_and_handles_an_empty_heatmap():
    image = Image.new("RGB", (300, 150), (90, 90, 90))
    pictures = render(image, np.zeros((3, 3)))
    assert pictures["overlay"].size == (300, 150)
    assert np.array_equal(np.asarray(pictures["overlay"]), np.asarray(image))
