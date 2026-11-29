"""Build the data file for the live demo page (demo.html).

The demo runs the real two-channel int8 EEGNet in the visitor's browser on two
hours of CHB-MIT EEG from one child: chb01_03.edf (seizure at 2996-3036 s,
caught) and chb01_01.edf (no seizure, two false alarms, close to this child's
average of about two an hour). The model is the
chb01 fold of eegnet-recnorm-temporal2-val3-median-int8, so it was trained and
tuned without ever seeing chb01 (or chb21, the same child).

This script writes assets/data/demo-data.js with:
  - the model's int8 weights, int32 biases and quantization scales, read from
    its model_int8.tflite (so the page needs no TFLite library)
  - for each hour, the 900 four-second windows of T7-P7 and T8-P8, prepared exactly as in
    training (0.5-40 Hz, 128 Hz, per-recording median/MAD) and quantized with
    the model's own input scale
  - the TFLite interpreter's probability for every window, so the page can
    check that its own arithmetic gives the same answer
  - the true seizure labels, threshold and the 2-of-3 alarm rule

It also runs the same integer arithmetic in numpy and prints how far it is
from the TFLite interpreter, as a check before the page is trusted.

Needs the cache from script 04 and the int8 results from script 09.
Run from the project root:  python code/site/make_demo_data.py
"""
import base64
import json
from pathlib import Path

import numpy as np

try:
    from tensorflow.lite import Interpreter
except ImportError:                                     # the small LiteRT runtime also works
    from ai_edge_litert.interpreter import Interpreter

PATIENT = "chb01"
# (file, seizures in seconds from chb01-summary.txt, label on the page)
RECORDINGS = [("chb01_03.edf", [[2996, 3036]], "An hour with a seizure"),
              ("chb01_01.edf", [], "A quiet hour, no seizure")]
RUN = Path("results/chbmit/eegnet-recnorm-temporal2-val3-median-int8/lopo") / PATIENT
CACHE = Path("data/cache/chbmit")
CHANNELS = {"T7-P7": 2, "T8-P8": 14}                    # positions in the 18-channel cache
OUT = Path("assets/data/demo-data.js")


def load_windows(edf):
    """Windows of one recording, in time order, normalised as in training."""
    m = dict(np.load(CACHE / f"{PATIENT}_meta.npz"))
    X = np.load(CACHE / f"{PATIENT}_X.npy", mmap_mode="r")
    idx = np.flatnonzero((m["edf_file"] == edf) & (m["aug"] == 0))
    idx = idx[np.argsort(m["start_s"][idx])]
    rs = np.load(CACHE / f"{PATIENT}_recstats.npz")
    row = list(rs["files"]).index(edf)
    ch = list(CHANNELS.values())
    center, scale = rs["center"][row][ch], rs["scale"][row][ch]
    x = np.asarray(X[idx][:, ch], np.float32)
    x = (x - center[None, :, None]) / scale[None, :, None]
    return x, m["start_s"][idx], m["y"][idx], m["seizure_frac"][idx]


def read_model(path):
    """Weights and quantization of the int8 EEGNet, in the order the graph uses them."""
    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    ops = [o for o in it._get_ops_details() if o["op_name"] != "DELEGATE"]
    t = {d["index"]: d for d in it.get_tensor_details()}

    def q(i):
        p = t[i]["quantization_parameters"]
        return [float(s) for s in p["scales"]], [int(z) for z in p["zero_points"]]

    def const(i):
        return it.get_tensor(i)

    layers, deq_from = [], None
    for o in ops:
        name, ins, outs = o["op_name"], list(o["inputs"]), list(o["outputs"])
        if name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            (s_in,), (z_in,) = q(ins[0])
            s_w, _ = q(ins[1])
            (s_out,), (z_out,) = q(outs[0])
            w = const(ins[1]).astype(np.int8)
            layers.append({"op": name, "w_shape": list(w.shape),
                           "w": base64.b64encode(w.tobytes()).decode(),
                           "b": const(ins[2]).astype(int).tolist(),
                           "s_in": s_in, "z_in": z_in, "s_w": s_w, "s_out": s_out, "z_out": z_out})
        elif name == "AVERAGE_POOL_2D":
            layers.append({"op": name})
        elif name == "DEQUANTIZE":                       # dequantize -> ELU -> quantize
            deq_from = ins[0]
        elif name == "QUANTIZE":
            (s_in,), (z_in,) = q(deq_from)
            (s_out,), (z_out,) = q(outs[0])
            layers.append({"op": "ELU", "s_in": s_in, "z_in": z_in, "s_out": s_out, "z_out": z_out})
        elif name == "LOGISTIC":
            (s_in,), (z_in,) = q(ins[0])
            (s_out,), (z_out,) = q(outs[0])
            layers.append({"op": name, "s_in": s_in, "z_in": z_in, "s_out": s_out, "z_out": z_out})
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    return it, inp, out, layers


def _round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)       # half away from zero, as TFLite does


def _requant(acc, L):
    m = np.asarray(L["s_in"]) * np.asarray(L["s_w"]) / L["s_out"]
    return np.clip(_round(acc * m) + L["z_out"], -128, 127).astype(np.int64)


def numpy_int8(xq, layers):
    """The same integer arithmetic as assets/js/demo.js, for one int8 window (2 x 512)."""
    a = xq.astype(np.int64)                              # H=2 channels, W=512 time, C=1
    a = a[:, :, None]
    pools = iter([4, 8])
    for L in layers:
        op = L["op"]
        if op in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            w = np.frombuffer(base64.b64decode(L["w"]), np.int8).reshape(L["w_shape"]).astype(np.int64)
            b = np.asarray(L["b"], np.int64)
            x = a - L["z_in"]
        if op == "CONV_2D":                              # w: out x kh x kw x in, SAME padding in time
            co, kh, kw, ci = w.shape
            H, W, _ = x.shape
            pl = (kw - 1) // 2
            xp = np.pad(x, ((0, 0), (pl, kw - 1 - pl), (0, 0)))
            Ho = H - kh + 1
            acc = np.zeros((Ho, W, co), np.int64)
            for k in range(kw):
                acc += np.einsum("hwc,oc->hwo", xp[:Ho, k:k + W], w[:, 0, k, :])
            a = _requant(acc + b, L)
        elif op == "DEPTHWISE_CONV_2D":                  # w: 1 x kh x kw x out
            _, kh, kw, co = w.shape
            H, W, ci = x.shape
            mult = co // ci
            xr = np.repeat(x, mult, axis=2)
            if kh > 1:                                   # spatial filter across the 2 channels, VALID
                acc = sum(xr[h] * w[0, h, 0] for h in range(kh))[None]
            else:                                        # temporal filter, SAME padding
                pl = (kw - 1) // 2
                xp = np.pad(xr, ((0, 0), (pl, kw - 1 - pl), (0, 0)))
                acc = sum(xp[:, k:k + W] * w[0, 0, k] for k in range(kw))
            a = _requant(acc + b, L)
        elif op == "ELU":
            v = (a - L["z_in"]) * L["s_in"]
            v = np.where(v > 0, v, np.expm1(v))
            a = np.clip(_round(v / L["s_out"]) + L["z_out"], -128, 127).astype(np.int64)
        elif op == "AVERAGE_POOL_2D":
            k = next(pools)
            H, W, C = a.shape
            s = a[:, :W // k * k].reshape(H, W // k, k, C).sum(axis=2)
            a = np.clip(np.where(s > 0, (s + k // 2) // k, -((-s + k // 2) // k)), -128, 127)
        elif op == "FULLY_CONNECTED":                    # flatten order: time, then feature map
            acc = (x.reshape(-1)[None] * w).sum(axis=1) + b
            a = _requant(acc, {**L, "s_w": L["s_w"][0]})
        elif op == "LOGISTIC":
            v = (a - L["z_in"]) * L["s_in"]
            a = np.clip(_round(1 / (1 + np.exp(-v)) / L["s_out"]) + L["z_out"], -128, 127)
    return int(a.ravel()[0])


def main():
    it, inp, out, layers = read_model(RUN / "model_int8.tflite")
    s, z = inp["quantization"]
    so, zo = out["quantization"]
    recs = []
    for edf, seizures, title in RECORDINGS:
        x, start, y, frac = load_windows(edf)
        xq = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        tfl = np.empty(len(xq), np.int64)
        for i in range(len(xq)):
            it.set_tensor(inp["index"], xq[i:i + 1])
            it.invoke()
            tfl[i] = int(it.get_tensor(out["index"]).ravel()[0])
        ours = np.array([numpy_int8(w, layers) for w in xq])
        diff = np.abs(ours - tfl)
        print(f"{edf}: numpy int8 vs TFLite: {np.mean(diff == 0):.1%} of windows identical, "
              f"largest gap {diff.max()} step(s) = {diff.max() * so:.4f} in probability")
        recs.append({"recording": edf, "title": title, "seizures_s": seizures,
                     "start_s": start.astype(int).tolist(), "label": y.astype(int).tolist(),
                     "seizure_frac": np.round(frac, 3).tolist(),
                     "x": base64.b64encode(xq.tobytes()).decode(),   # windows x 2 x 512, int8
                     "tflite_q": tfl.astype(int).tolist()})          # the interpreter's int8 output

    metrics = json.loads((RUN / "metrics.json").read_text())
    config = json.loads((RUN / "config.json").read_text())
    data = {
        "patient": PATIENT, "fs": 128, "win_s": 4, "channels": list(CHANNELS),
        "threshold": metrics["threshold"], "alarm_rule": [2, 3],
        "in_scale": float(s), "in_zero": int(z), "out_scale": float(so), "out_zero": int(zo),
        "recordings": recs,
        "model": {"file_kb": metrics["model_kb"], "params": metrics["params"],
                  "train": config["train"], "val": config["val"], "layers": layers},
    }
    OUT.write_text("// Made by code/site/make_demo_data.py. Do not edit by hand.\n"
                   "window.DEMO = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
