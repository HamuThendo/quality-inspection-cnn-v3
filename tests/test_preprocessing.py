import io

import numpy as np
import pytest
from PIL import Image

from model.cnn_model import build_model
from model.config import TrainConfig
from model.preprocessing import decode_image, to_model_input


def test_network_scales_pixels_like_mobilenet_expects():
    import keras

    model = build_model(TrainConfig(image_size=96), weights=None)
    scale = keras.Model(model.input, model.get_layer("mobilenet_preprocess").output)
    pixels = np.random.default_rng(0).integers(0, 256, (1, 96, 96, 3)).astype("float32")
    expected = keras.applications.mobilenet_v2.preprocess_input(pixels.copy())
    assert np.allclose(scale(pixels), expected, atol=1e-5)


def test_model_input_is_raw_0_to_255():
    out = to_model_input(Image.new("L", (50, 80), 255), 96)
    assert out.shape == (96, 96, 3)
    assert out.dtype == np.uint8
    assert out.max() == 255


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "CMYK", "1"])
def test_every_colour_mode_becomes_rgb(mode):
    buffer = io.BytesIO()
    Image.new(mode, (70, 70)).save(buffer, "JPEG" if mode == "CMYK" else "PNG")
    assert decode_image(buffer.getvalue()).mode == "RGB"


def test_phone_rotation_tag_is_applied():
    image = Image.new("L", (80, 40))
    exif = image.getexif()
    exif[0x0112] = 6  # rotated 90 degrees
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif)
    assert decode_image(buffer.getvalue()).size == (40, 80)
