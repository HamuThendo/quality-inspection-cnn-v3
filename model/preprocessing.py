"""Image decoding and resizing, shared by training, evaluation and the API.

Pixel scaling to [-1, 1] (what the ImageNet MobileNetV2 weights expect) is NOT done
here. It is a layer inside the network, so it is saved with the model and
cannot differ between training and inference.
"""

import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
DEFAULT_MAX_PIXELS = 40_000_000


class ImageError(ValueError):
    """The bytes are not an image we can inspect."""

    status_code = 400
    code = "invalid_image"


class UnsupportedFormatError(ImageError):
    status_code = 415
    code = "unsupported_format"


class ImageTooLargeError(ImageError):
    status_code = 413
    code = "image_too_large"


def decode_image(data: bytes, max_pixels: int = DEFAULT_MAX_PIXELS) -> Image.Image:
    """Decode untrusted bytes to an upright RGB image, or raise ImageError."""
    if not data:
        raise ImageError("The file is empty.")
    try:
        with warnings.catch_warnings():
            # Our own pixel limit below replaces Pillow's warning.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))
            if image.format not in ALLOWED_FORMATS:
                raise UnsupportedFormatError(
                    f"{image.format} is not supported. Use JPEG, PNG, WEBP or BMP."
                )
            # The header gives the size, so a decompression bomb is refused before decoding.
            if image.width * image.height > max_pixels:
                raise ImageTooLargeError(
                    f"{image.width}x{image.height} exceeds the {max_pixels:,} pixel limit."
                )
            image.load()
    except ImageError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError("The image dimensions are too large.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageError("The file is corrupted or is not an image.") from exc
    return ImageOps.exif_transpose(image).convert("RGB")


def to_model_input(image: Image.Image, size: int) -> np.ndarray:
    """Resize to (size, size, 3) uint8 in the 0-255 range."""
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def domain_warnings(image: Image.Image) -> list[str]:
    """Cheap checks for images that cannot resemble the greyscale training data."""
    found = []
    if min(image.size) < 64:
        found.append("Image is smaller than 64 px, too small to inspect.")
    small = np.asarray(image.resize((64, 64)), dtype=np.int16)
    if float((small.max(axis=2) - small.min(axis=2)).mean()) > 20:
        found.append("Colour image: the model was trained on greyscale tile photos.")
    if float(small.mean(axis=2).std()) < 1.0:
        found.append("Image is blank, so there is no surface to inspect.")
    return found
