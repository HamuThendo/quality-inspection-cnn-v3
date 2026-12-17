"""Train the classifier and save it with its metadata.

python -m scripts.train --data data
"""

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from model.cnn_model import OUTPUT_LAYER, PATCH_LAYER, build_model, set_trainable
from model.config import CLASS_NAMES, TrainConfig
from model.dataset import load_patch_targets, load_split, training_stream, validate_dataset
from model.evaluation import choose_threshold, classification_metrics


class Trainer:
    """Trains in two phases and remembers the weights with the best validation ROC-AUC."""

    def __init__(self, model, config: TrainConfig, batches, x_val, y_val):
        self.model, self.config = model, config
        self.batches, self.x_val, self.y_val = batches, x_val, y_val
        outputs = [model.get_layer(OUTPUT_LAYER).input, model.get_layer(PATCH_LAYER).output]
        self.logits = keras.Model(model.input, outputs)
        self.history: list[dict] = []
        self.best_auc, self.best_weights = -1.0, None

    def _make_step(self, optimizer, variables, averages):
        patch_weight, decay = self.config.patch_loss_weight, self.config.averaging

        @tf.function
        def step(images, patches, labels, known):
            with tf.GradientTape() as tape:
                image_logit, patch_logits = self.logits(images, training=True)
                image_loss = tf.nn.sigmoid_cross_entropy_with_logits(labels[:, None], image_logit)
                # Defective patches are rare, so each one counts three times.
                patch_loss = tf.nn.weighted_cross_entropy_with_logits(patches, patch_logits, 3.0)
                patch_loss = tf.reduce_mean(patch_loss, axis=(1, 2, 3)) * known
                loss = tf.reduce_mean(image_loss) + patch_weight * tf.reduce_mean(patch_loss)
            gradients, _ = tf.clip_by_global_norm(tape.gradient(loss, variables), 1.0)
            optimizer.apply_gradients(zip(gradients, variables, strict=True))
            for average, variable in zip(averages, variables, strict=True):
                average.assign(decay * average + (1 - decay) * variable)
            return loss

        return step

    def run(self, phase: str, steps: int, learning_rate: float) -> None:
        if steps <= 0:
            return
        per_epoch = min(self.config.steps_per_epoch, steps)
        warmup = min(per_epoch, steps // 2)
        schedule = keras.optimizers.schedules.CosineDecay(
            learning_rate / 10, max(steps - warmup, 1), warmup_target=learning_rate,
            warmup_steps=warmup,
        )  # fmt: skip
        optimizer = keras.optimizers.AdamW(schedule, weight_decay=self.config.weight_decay)
        variables = self.logits.trainable_variables
        averages = [tf.Variable(v, trainable=False) for v in variables]
        step = self._make_step(optimizer, variables, averages)
        losses = []
        for number in range(1, steps + 1):
            losses.append(float(step(*next(self.batches))))
            if number % per_epoch and number != steps:
                continue
            # Judge the averaged weights, which jump around far less than the latest ones.
            latest = [v.numpy() for v in variables]
            for variable, average in zip(variables, averages, strict=True):
                variable.assign(average)
            probabilities = self.predict()
            metrics = classification_metrics(self.y_val, probabilities, 0.5)
            clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
            val_loss = -np.mean(np.where(self.y_val == 1, np.log(clipped), np.log(1 - clipped)))
            row = {
                "epoch": len(self.history) + 1,
                "phase": phase,
                "loss": round(float(np.mean(losses)), 5),
                "val_image_loss": round(float(val_loss), 5),
                "val_accuracy": round(metrics["accuracy"], 5),
                "val_auc": round(metrics["roc_auc"], 5),
            }
            print(row, flush=True)
            self.history.append(row)
            losses = []
            if metrics["roc_auc"] > self.best_auc:
                self.best_auc = metrics["roc_auc"]
                self.best_weights = self.model.get_weights()
            if number != steps:
                for variable, value in zip(variables, latest, strict=True):
                    variable.assign(value)

    def predict(self) -> np.ndarray:
        return self.model.predict(self.x_val, batch_size=32, verbose=0)[:, 0]


def parse_arguments() -> tuple[argparse.Namespace, TrainConfig]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("saved_model"))
    parser.add_argument("--weights", default="imagenet", help="imagenet, none, or an .h5 path")
    parser.add_argument("--dataset-name", default="Magnetic Tile Defect (Huang et al., 2020)")
    for item in fields(TrainConfig):
        flag = "--" + item.name.replace("_", "-")
        parser.add_argument(flag, type=type(item.default), default=item.default)
    args = parser.parse_args()
    return args, TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})


def main() -> None:
    args, config = parse_arguments()
    keras.utils.set_random_seed(config.seed)
    tf.config.experimental.enable_op_determinism()

    report = validate_dataset(args.data)
    print("Dataset:", json.dumps(report))
    synthetic = (args.data / "SYNTHETIC.json").exists()
    paths, x_train, y_train = load_split(args.data, "train", config.image_size)
    patches, known = load_patch_targets(paths, args.data, config.image_size)
    _, x_val, y_val = load_split(args.data, "validation", config.image_size)
    batches = iter(
        training_stream(x_train, patches, y_train, known, config.batch_size, config.seed)
    )

    model = build_model(config, None if args.weights == "none" else args.weights)
    trainer = Trainer(model, config, batches, x_val, y_val)
    trainer.run("head", config.head_steps, config.head_lr)
    set_trainable(model, config.fine_tune_from)
    trainer.run("fine_tune", config.fine_tune_steps, config.fine_tune_lr)
    model.set_weights(trainer.best_weights)

    scores = trainer.predict()
    threshold = choose_threshold(y_val, scores, config.target_recall)
    metrics = classification_metrics(y_val, scores, threshold)

    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "quality_model.keras"
    model.save(model_path)
    reloaded = keras.models.load_model(model_path, compile=False)
    again = reloaded.predict(x_val, batch_size=32, verbose=0)[:, 0]
    if not np.allclose(scores, again, atol=1e-4):
        raise RuntimeError("The saved model does not reproduce the trained model's predictions.")

    metadata = {
        "model_version": datetime.now(UTC).strftime("3.0.0+%Y%m%d%H%M"),
        "architecture": "MobileNetV2 (ImageNet) with a 16 px patch-level defect head",
        "class_names": list(CLASS_NAMES),
        "image_size": config.image_size,
        "threshold": threshold,
        "threshold_rule": f"highest with validation recall >= {config.target_recall}",
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "dataset": "Synthetic demo images" if synthetic else args.dataset_name,
        "dataset_counts": report["counts"],
        "config": config.to_dict(),
        "validation_metrics": metrics,
        "versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
        },
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (args.output / "training_history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trainer.history[0]))
        writer.writeheader()
        writer.writerows(trainer.history)
    print(f"Saved {model_path}. Threshold {threshold:.4f}")
    print("Validation:", json.dumps(metrics))


if __name__ == "__main__":
    main()
