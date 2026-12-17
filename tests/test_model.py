import json
import shutil

import numpy as np
import pytest
from PIL import Image

from model.cnn_model import TopPatchMean, build_model, set_trainable
from model.config import TrainConfig
from model.dataset import (
    DatasetError,
    load_patch_targets,
    load_split,
    training_stream,
    validate_dataset,
)
from model.evaluation import (
    choose_threshold,
    classification_metrics,
    grouped_confidence_intervals,
    roc_auc,
)
from model.generate_data import SurfaceConfig, generate_dataset
from model.inference import Inspector, ModelLoadError
from scripts.prepare_data import assign_splits

SIZES = {"train": 4, "validation": 2, "test": 2}


def test_fine_tuning_keeps_batch_norm_frozen():
    model = build_model(TrainConfig(image_size=96), weights=None)
    assert not model.get_layer("block_16_expand").trainable
    set_trainable(model, "block_10_expand")
    assert model.get_layer("block_16_expand").trainable
    assert not model.get_layer("block_9_expand").trainable
    assert not model.get_layer("block_16_expand_BN").trainable
    assert model.get_layer("head_fine").trainable


def test_one_bad_patch_is_enough_to_raise_the_image_score():
    patches = np.full((1, 20, 20, 1), -5.0, dtype="float32")
    clean = float(TopPatchMean()(patches)[0, 0])
    patches[0, 3, 4:8, 0] = 5.0  # a crack covering 4 of 400 patches
    assert clean == -5
    assert float(TopPatchMean()(patches)[0, 0]) == 5


def test_patch_targets_follow_the_mask(tmp_path):
    (tmp_path / "masks").mkdir()
    mask = np.zeros((100, 200), np.uint8)
    mask[90:, :10] = 255  # bottom-left corner
    Image.fromarray(mask).save(tmp_path / "masks" / "bad.png")
    folder = tmp_path / "train"
    paths = [folder / "good/ok.png", folder / "defective/bad.png", folder / "defective/nomask.png"]
    targets, known = load_patch_targets(paths, tmp_path, 160)
    assert known.tolist() == [1, 1, 0]
    assert targets.sum(axis=(1, 2, 3)).tolist() == [0, 1, 0]
    assert targets[1, 9, 0, 0] == 1


def test_labels_follow_the_crop():
    images = np.zeros((4, 160, 160, 3), np.uint8)
    patches = np.zeros((4, 10, 10, 1), np.float32)
    patches[2:, 0, 0] = 1  # in the corner, where some crops lose it
    labels, known = np.array([0, 0, 1, 1], np.float32), np.ones(4, np.float32)
    seen = set()
    for _, targets, label, _ in training_stream(images, patches, labels, known, 8, 0).take(20):
        assert np.array_equal(targets.numpy().max(axis=(1, 2, 3)), label.numpy())
        seen |= set(label.numpy().tolist())
    assert seen == {0, 1}


def test_defects_without_a_mask_keep_their_label():
    images, patches = np.zeros((4, 160, 160, 3), np.uint8), np.zeros((4, 10, 10, 1), np.float32)
    labels, known = np.array([0, 0, 1, 1], np.float32), np.array([1, 1, 0, 0], np.float32)
    for _, _, label, sure in training_stream(images, patches, labels, known, 8, 0).take(5):
        assert np.array_equal(label.numpy(), 1 - sure.numpy())


def test_metrics_on_a_hand_worked_example():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.75, 0.3, 0.2, 0.1])
    m = classification_metrics(labels, scores, 0.5)
    assert m["confusion"] == {
        "defect_caught": 3,
        "defect_missed": 1,
        "good_rejected": 1,
        "good_accepted": 3,
    }
    assert m["false_acceptance_rate"] == 0.25
    assert m["false_rejection_rate"] == 0.25
    assert m["roc_auc"] == pytest.approx(12.5 / 16)


def test_auc_extremes():
    labels = np.array([0, 0, 1, 1])
    assert roc_auc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 1
    assert roc_auc(labels, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_threshold_reaches_the_target_recall():
    labels = np.r_[np.ones(100), np.zeros(50)]
    scores = np.random.default_rng(1).random(150)
    threshold = choose_threshold(labels, scores, 0.95)
    assert (scores[labels == 1] >= threshold).mean() == 0.95


def test_intervals_treat_photos_of_one_product_as_one():
    labels = np.repeat([1, 1, 1, 1, 0, 0, 0, 0], 10)
    scores = np.repeat([0.9, 0.9, 0.1, 0.9, 0.1, 0.1, 0.1, 0.9], 10)
    by_product = grouped_confidence_intervals(labels, scores, np.arange(80) // 10, 0.5, 300)
    by_photo = grouped_confidence_intervals(labels, scores, np.arange(80), 0.5, 300)
    assert np.ptp(by_product["recall"]) > 1.5 * np.ptp(by_photo["recall"])


def test_every_tile_stays_in_one_split():
    tiles = [i // 6 for i in range(600)]
    defects = ["Crack" if t % 4 == 0 else "Free" for t in tiles]
    splits = assign_splits(tiles, defects, seed=1)
    assert set(splits) == set(tiles)
    shares = np.mean([splits[t] == "train" for t in tiles])
    assert shares == pytest.approx(0.6, abs=0.05)


def test_synthetic_data_is_repeatable_and_labelled(tmp_path):
    config = SurfaceConfig(size=64)
    generate_dataset(tmp_path / "a", SIZES, seed=3, config=config)
    generate_dataset(tmp_path / "b", SIZES, seed=3, config=config)
    _, first, labels = load_split(tmp_path / "a", "train", 64)
    _, second, _ = load_split(tmp_path / "b", "train", 64)
    assert np.array_equal(first, second)
    assert labels.tolist() == [0] * 4 + [1] * 4
    assert json.loads((tmp_path / "a" / "SYNTHETIC.json").read_text())["synthetic"] is True


def test_dataset_checks_catch_leaks_broken_files_and_empty_classes(tmp_path):
    generate_dataset(tmp_path, SIZES, config=SurfaceConfig(size=64))
    assert validate_dataset(tmp_path)["counts"]["train"] == {"good": 4, "defective": 4}
    source = next((tmp_path / "train" / "good").iterdir())
    copy = tmp_path / "test" / "good" / "copy.png"
    shutil.copy(source, copy)
    with pytest.raises(DatasetError, match="more than one split"):
        validate_dataset(tmp_path)
    copy.write_bytes(b"broken")
    with pytest.raises(DatasetError, match="Unreadable"):
        validate_dataset(tmp_path)
    shutil.rmtree(tmp_path / "test" / "defective")
    with pytest.raises(DatasetError, match="No images"):
        validate_dataset(tmp_path)


def test_loader_refuses_damaged_or_mismatched_models(model_dir, tmp_path):
    folder = tmp_path / "m"
    shutil.copytree(model_dir, folder)
    metadata = json.loads((folder / "metadata.json").read_text())

    (folder / "metadata.json").write_text(json.dumps({**metadata, "image_size": 128}))
    with pytest.raises(ModelLoadError, match="input size"):
        Inspector(folder)

    (folder / "metadata.json").write_text(json.dumps(metadata))
    (folder / "quality_model.keras").write_bytes(b"damaged")
    with pytest.raises(ModelLoadError, match="does not match"):
        Inspector(folder)

    (folder / "metadata.json").write_text("{")
    with pytest.raises(ModelLoadError, match="not valid JSON"):
        Inspector(folder)
