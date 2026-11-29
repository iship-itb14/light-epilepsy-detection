"""Prune the saved CHB-MIT models to 50, 70 and 80% zero weights, with fine-tuning, and score them like the others (decision 3.29).

Input:  results/chbmit/<run>/lopo/<patient>/model.keras, config.json, metrics.json (script 05)
        data/cache/chbmit/ (script 04)
Output: results/chbmit/<run>-prune<NN>/lopo/<patient>/   (NN = 50, 70, 80)
          model.keras           the pruned model (zeros stored as zeros, normalisation built in)
          history.csv           training loss, sparsity and validation score per epoch
          metrics.json          threshold, validation and test scores, weights left, sizes
          test_predictions.npz  probability for every test window
          config.json           where it came from and the settings used

For each saved model and each target sparsity:
1. Start from the trained weights (not from scratch).
2. Fine-tune with the run's own batches, augmentation and loss (script 05),
   at a lower learning rate. At the start of each of the first --ramp epochs
   the target rises along the usual cubic schedule (Zhu and Gupta, 2017):
   for 80% and 5 ramp epochs that is 39, 63, 75, 79, 80%. In every
   convolution and dense layer, the smallest weights by size are set to zero
   until that layer reaches the target, and they are set to zero again after
   every batch, so they stay zero. Biases, batch-norm values and the fixed
   normalisation layer are not pruned.
3. After each epoch at full sparsity, score the validation patients with the
   run's own rule (3.25) and keep the best epoch; stop after --patience
   epochs without improvement. Epochs still on the way to the target are
   never kept.
4. Pick the threshold on the validation patients, score the test patient with
   the 2-of-3 alarm rule (seizure/scoring.py).
5. Record weights left, and file sizes: model.keras, float32 TFLite, and both
   gzipped. Zero weights only make a file smaller once it is compressed, and
   they do not make a dense TFLite model faster.

The pruned runs land next to the others, so code/06_summarise_chbmit.py lists
them, and code/09_quantize_chbmit.py --runs <run>-prune80 makes them int8.

Run from the project root:
  python code/10_prune_chbmit.py                                   # both 2-channel runs, 50/70/80%, all folds
  python code/10_prune_chbmit.py --folds chb01                     # one fold, as a first check
"""
import argparse
import contextlib
import csv
import gzip
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow's info messages
import keras
import numpy as np
import tensorflow as tf

from seizure.data import BalancedBatches, predict_patients
from seizure.scoring import pick_threshold, score

RESULTS = Path("results/chbmit")
RUNS = ["eegnet-recnorm-temporal2-val3-median", "cnn-reg-recnorm-aug-temporal2-val3-median"]
SKIP = (keras.layers.BatchNormalization, keras.layers.Normalization)


def prunable(model):
    """Every kernel of the convolution and dense layers (not biases, batch norm or normalisation)."""
    return [v for layer in model.layers if not isinstance(layer, SKIP)
            for v in layer.trainable_weights if v.name.endswith("kernel")]


def target_at(epoch, final, ramp):
    """Cubic schedule: fast at first, levelling off at the final sparsity after `ramp` epochs."""
    done = min(1.0, (epoch + 1) / ramp)
    return final * (1 - (1 - done) ** 3)


class Pruner(keras.callbacks.Callback):
    """Raise the sparsity at the start of each epoch, and keep pruned weights at zero after every batch."""

    def __init__(self, final, ramp):
        super().__init__()
        self.final, self.ramp = final, ramp
        self.masks, self.sparsity = [], 0.0

    def on_train_begin(self, logs=None):
        self.vars = prunable(self.model)

    def on_epoch_begin(self, epoch, logs=None):
        self.sparsity = target_at(epoch, self.final, self.ramp)
        self.masks = []
        for v in self.vars:
            w = np.abs(v.numpy())
            k = int(round(self.sparsity * w.size))          # how many weights to zero in this layer
            mask = np.ones(w.size, bool)
            if k:
                mask[np.argsort(w, axis=None, kind="stable")[:k]] = False
            self.masks.append(mask.reshape(w.shape))
        self.apply()

    def on_train_batch_end(self, batch, logs=None):
        self.apply()

    def apply(self):
        for v, m in zip(self.vars, self.masks):
            v.assign(v.numpy() * m)

    def on_epoch_end(self, epoch, logs=None):
        logs["sparsity"] = self.sparsity


class ValidationScore(keras.callbacks.Callback):
    """As in script 05, but only epochs at the final sparsity can be kept."""

    def __init__(self, pruner, val, cfg, patience, weights_path):
        super().__init__()
        self.pruner, self.val, self.cfg = pruner, val, cfg
        self.patience, self.weights_path = patience, weights_path
        self.best, self.best_epoch, self.wait = None, -1, 0

    def on_epoch_end(self, epoch, logs=None):
        c = self.cfg
        r = pick_threshold(predict_patients(self.model, self.val, norm=c["norm"], channels=c["channels"]),
                           c["max_fa"], c["fa_rule"])
        logs["val_sensitivity"], logs["val_fa_per_hour"] = r["sensitivity"], r["fa_per_hour"]
        logs["val_threshold"] = r["threshold"]
        at_target = self.pruner.sparsity >= self.pruner.final - 1e-9
        mark = ""
        if at_target:
            key = (r["meets_fa_limit"], r["sensitivity"], -r["fa_per_hour"])
            if self.best is None or key > self.best:
                self.best, self.best_epoch, self.wait = key, epoch, 0
                self.model.save_weights(self.weights_path)
                mark = "  (best so far)"
            else:
                self.wait += 1
                if self.wait >= self.patience:
                    self.model.stop_training = True
        else:
            mark = "  (still pruning, not kept)"
        print(f"  sparsity {self.pruner.sparsity:.0%} | val: sensitivity {r['sensitivity']:.3f} "
              f"at {r['fa_per_hour']:.2f} false alarms/h, threshold {r['threshold']:.3f}{mark}")


def tflite_float32(model):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    with contextlib.redirect_stdout(io.StringIO()):     # the converter prints every tensor it exports
        return conv.convert()


def gzip_kb(data):
    return round(len(gzip.compress(data, compresslevel=9, mtime=0)) / 1024, 1)


def kernel_counts(model):
    vs = prunable(model)
    return sum(int(v.numpy().size) for v in vs), sum(int(np.count_nonzero(v.numpy())) for v in vs)


def prune_fold(run, src, final, args):
    cfg = json.loads((src / "config.json").read_text())
    fm = json.loads((src / "metrics.json").read_text())
    c = {"norm": cfg.get("norm", "train"), "channels": cfg.get("channels", "all"),
         "max_fa": cfg.get("max_fa", 1.0), "fa_rule": cfg.get("fa_rule", "pooled")}
    train, val, test = cfg["train"], cfg["val"], cfg["test"]
    name = f"{run}-prune{round(final * 100)}"
    out = RESULTS / name / "lopo" / test[0]
    if args.skip_existing and (out / "metrics.json").exists():
        print(f"{out} already has results; skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(args.seed)
    print(f"{name} | test {test[0]} | val {val}")

    model = keras.models.load_model(src / "model.keras", compile=False)
    model.compile(optimizer=keras.optimizers.Adam(args.lr), loss="binary_crossentropy", weighted_metrics=[])
    batches = BalancedBatches(train, cfg["batch_size"], int(cfg["neg_per_pos"]), cfg["pos_weight"],
                              args.seed, c["norm"], cfg.get("augment", False), c["channels"])
    pruner = Pruner(final, args.ramp)
    weights_path = out / "best.weights.h5"
    val_cb = ValidationScore(pruner, val, c, args.patience, weights_path)
    t0 = time.time()
    hist = model.fit(batches, epochs=args.epochs, callbacks=[pruner, val_cb], verbose=2)
    minutes = (time.time() - t0) / 60

    model.load_weights(weights_path)
    weights_path.unlink()
    n_kernel, nz_kernel = kernel_counts(model)
    model.save(out / "model.keras")
    val_r = pick_threshold(predict_patients(model, val, norm=c["norm"], channels=c["channels"]),
                           c["max_fa"], c["fa_rule"])
    test_p = predict_patients(model, test, norm=c["norm"], channels=c["channels"])
    test_r = score(test_p, val_r["threshold"])
    np.savez_compressed(out / "test_predictions.npz", **test_p)

    # sizes of the unpruned model, made the same way, for a fair comparison
    dense = keras.models.load_model(src / "model.keras", compile=False)
    f32_dense, f32_pruned = tflite_float32(dense), tflite_float32(model)

    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        keys = list(hist.history)
        w.writerow(["epoch"] + keys)
        for i in range(len(hist.history[keys[0]])):
            w.writerow([i + 1] + [hist.history[k][i] for k in keys])
    params = fm["params"]
    metrics = {"model": name, "split": "lopo", "test_patients": test, "channels": fm.get("channels"),
               "source_run": run, "target_sparsity": final,
               "kernel_sparsity": round(1 - nz_kernel / n_kernel, 4),
               "params": params, "nonzero_params": params - (n_kernel - nz_kernel),
               "best_epoch": val_cb.best_epoch + 1, "epochs_run": len(hist.history["loss"]),
               "train_minutes": round(minutes, 1),
               "model_kb": round((out / "model.keras").stat().st_size / 1024, 1),
               "float32_tflite_kb": round(len(f32_pruned) / 1024, 1),
               "float32_tflite_gzip_kb": gzip_kb(f32_pruned),
               "unpruned_float32_tflite_kb": round(len(f32_dense) / 1024, 1),
               "unpruned_float32_tflite_gzip_kb": gzip_kb(f32_dense),
               "threshold": val_r["threshold"], "val": val_r, "test": test_r, "float_test": fm["test"]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps({**cfg, **vars(args), "source": str(src),
                                                 "target_sparsity": final}, indent=2))
    ft = fm["test"]
    print(f"  {test[0]} at {final:.0%}: weights {params:,} -> {metrics['nonzero_params']:,} non-zero, "
          f"gzipped TFLite {metrics['unpruned_float32_tflite_gzip_kb']:.0f} -> {metrics['float32_tflite_gzip_kb']:.0f} KB, "
          f"seizures {ft['seizures_detected']}/{ft['seizures']} -> {test_r['seizures_detected']}/{test_r['seizures']}, "
          f"sens {ft['sensitivity']:.3f} -> {test_r['sensitivity']:.3f}, "
          f"FA/h {ft['fa_per_hour']:.2f} -> {test_r['fa_per_hour']:.2f}  ({minutes:.1f} min)\n")


def summary_line(name, rows):
    def med(key, part):
        return float(np.nanmedian([r[part][key] for r in rows]))
    caught = lambda part: sum(r[part]["seizures_detected"] for r in rows)
    total = sum(r["test"]["seizures"] for r in rows)
    return (f"{name:52s} {len(rows):2d} folds | seizures {caught('float_test')} -> {caught('test')} of {total} | "
            f"median sens {med('sensitivity', 'float_test'):.2f} -> {med('sensitivity', 'test'):.2f} | "
            f"median FA/h {med('fa_per_hour', 'float_test'):.2f} -> {med('fa_per_hour', 'test'):.2f} | "
            f"non-zero {rows[0]['params']:,} -> {rows[0]['nonzero_params']:,} | gzipped TFLite "
            f"{np.median([r['unpruned_float32_tflite_gzip_kb'] for r in rows]):.0f} -> "
            f"{np.median([r['float32_tflite_gzip_kb'] for r in rows]):.0f} KB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", default=RUNS, help="trained runs to prune (folders in results/chbmit)")
    ap.add_argument("--sparsity", nargs="+", type=float, default=[0.5, 0.7, 0.8], help="fractions of weights set to zero")
    ap.add_argument("--folds", nargs="+", help="test patients to do, e.g. chb01 chb03 (default: all saved)")
    ap.add_argument("--epochs", type=int, default=15, help="most fine-tuning epochs, ramp included")
    ap.add_argument("--ramp", type=int, default=5, help="epochs to reach the final sparsity")
    ap.add_argument("--patience", type=int, default=5, help="epochs at full sparsity without improvement before stopping")
    ap.add_argument("--lr", type=float, default=1e-4, help="fine-tuning learning rate (training used 1e-3)")
    ap.add_argument("--skip-existing", action="store_true", help="skip folds that already have pruned results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for run in args.runs:
        folds = sorted((RESULTS / run / "lopo").glob("chb*/model.keras"))
        if args.folds:
            folds = [f for f in folds if f.parent.name in args.folds]
        if not folds:
            print(f"{run}: no saved LOPO models found; skipping")
            continue
        for final in args.sparsity:
            for f in folds:
                prune_fold(run, f.parent, final, args)

    print("\nunpruned -> pruned (threshold re-picked on validation)")
    for run in args.runs:
        for final in args.sparsity:
            name = f"{run}-prune{round(final * 100)}"
            done = [json.loads(p.read_text()) for p in sorted((RESULTS / name / "lopo").glob("chb*/metrics.json"))]
            if done:
                print(summary_line(name, done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
