"""MobileNetV2 transfer learning with a patch-level defect head.

Averaging the whole feature map into one vector, as versions 1 and 2 did, dilutes a hairline
crack until it disappears. Here every 16x16 px patch gets its own defect score, and the image
score is the mean of the few most suspicious patches.
"""

import keras
from keras import layers

from model.config import TrainConfig

PATCH = 16  # input pixels covered by one cell of the patch map
TOP_PATCHES = 4
FEATURE_LAYER = "defect_features"  # Grad-CAM explains this layer
PATCH_LAYER = "patch_logits"
OUTPUT_LAYER = "p_defective"


@keras.saving.register_keras_serializable(package="quality_inspection")
class TopPatchMean(layers.Layer):
    """Average the k highest patch scores of each image."""

    def __init__(self, k: int = TOP_PATCHES, **kwargs):
        super().__init__(**kwargs)
        self.k = k

    def call(self, patch_logits):
        _, height, width, channels = patch_logits.shape
        flat = keras.ops.reshape(patch_logits, (-1, height * width * channels))
        return keras.ops.mean(keras.ops.top_k(flat, self.k)[0], axis=-1, keepdims=True)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 1)

    def get_config(self):
        return {**super().get_config(), "k": self.k}


def build_model(config: TrainConfig, weights: str | None = "imagenet") -> keras.Model:
    """Build the classifier. `weights` is "imagenet", a path to an .h5 file, or None.

    The backbone is built on our own input tensor, so its layers belong to the outer
    model. A nested backbone is what broke Grad-CAM in versions 1 and 2.
    """
    size = config.image_size
    if size % 32:
        raise ValueError("image_size must be a multiple of 32")
    inputs = keras.Input((size, size, 3), name="image")
    x = layers.Rescaling(1 / 127.5, offset=-1, name="mobilenet_preprocess")(inputs)
    backbone = keras.applications.MobileNetV2(input_tensor=x, include_top=False, weights=weights)
    fine = backbone.get_layer("block_13_expand_relu").output  # 16 px stride, sharp
    coarse = backbone.output  # 32 px stride, more context
    fine = layers.Conv2D(96, 1, activation="relu", name="head_fine")(fine)
    coarse = layers.Conv2D(96, 1, activation="relu", name="head_coarse")(coarse)
    coarse = layers.UpSampling2D(2, interpolation="bilinear", name="head_upsample")(coarse)
    x = layers.Concatenate(name="head_concat")([fine, coarse])
    x = layers.SpatialDropout2D(0.2, name="head_dropout")(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu", name=FEATURE_LAYER)(x)
    # The negative bias starts training from "most patches are fine".
    start = keras.initializers.Constant(-3.0)
    x = layers.Conv2D(1, 1, bias_initializer=start, name=PATCH_LAYER)(x)
    x = TopPatchMean(name="image_logit")(x)
    outputs = layers.Activation("sigmoid", name=OUTPUT_LAYER)(x)
    model = keras.Model(inputs, outputs, name="quality_inspector")
    set_trainable(model, None)
    return model


def set_trainable(model: keras.Model, fine_tune_from: str | None) -> None:
    """Freeze the backbone, optionally unfreezing it from one layer onwards.

    Backbone batch-norm layers always stay frozen: small batches from a small
    dataset would otherwise corrupt the ImageNet statistics.
    """
    names = [layer.name for layer in model.layers]
    start = names.index(fine_tune_from) if fine_tune_from else len(names)
    for i, layer in enumerate(model.layers):
        if layer.name.startswith("head_") or layer.name in (FEATURE_LAYER, PATCH_LAYER):
            layer.trainable = True
        else:
            layer.trainable = i >= start and not isinstance(layer, layers.BatchNormalization)
