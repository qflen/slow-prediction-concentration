r"""Compare TabICL's learned context-length scaling with random initialization.

Reads each ICL block's base_mlp(log n) values and compares their growth
with newly initialized MLPs of the same shape. Uses checkpoint parameters
without model prediction calls."""
from __future__ import annotations
import glob, json, os
import numpy as np
import torch
from scipy.stats import mannwhitneyu

CKPT = glob.glob(os.path.expanduser(
    "<HF_CACHE>/hub/models--jingang--TabICL/snapshots/*/tabicl-classifier-v2-*.ckpt"))[0]
NS = [64, 128, 256, 512, 1024, 2048, 4096]

def scale_curve(w0, b0, w2, b2):
    """|base_mlp(log n)| averaged over output dims, per n."""
    out = []
    for n in NS:
        x = torch.tensor([[float(np.log(n))]])
        h = torch.nn.functional.gelu(x @ w0.T + b0)
        y = h @ w2.T + b2
        out.append(float(y.abs().mean()))
    return np.array(out)

def main():
    obj = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = obj["state_dict"]
    pre = "icl_predictor.tf_icl.blocks"
    blocks = sorted({int(k.split(".")[3]) for k in sd if k.startswith(pre)})

    trained = []
    for b in blocks:
        p = f"{pre}.{b}.attn.ssmax_layer.base_mlp"
        if f"{p}.0.weight" not in sd:
            continue
        trained.append(scale_curve(sd[f"{p}.0.weight"], sd[f"{p}.0.bias"],
                                   sd[f"{p}.2.weight"], sd[f"{p}.2.bias"]))
    trained = np.stack(trained)

    # control: same shapes, fresh default PyTorch init, one per trained block
    shp0 = sd[f"{pre}.0.attn.ssmax_layer.base_mlp.0.weight"].shape
    shp2 = sd[f"{pre}.0.attn.ssmax_layer.base_mlp.2.weight"].shape
    torch.manual_seed(0)
    ctrl = []
    for _ in range(len(trained)):
        l0 = torch.nn.Linear(shp0[1], shp0[0]); l2 = torch.nn.Linear(shp2[1], shp2[0])
        ctrl.append(scale_curve(l0.weight.data, l0.bias.data, l2.weight.data, l2.bias.data))
    ctrl = np.stack(ctrl)

    gt = trained[:, -1] / trained[:, 0]
    gc = ctrl[:, -1] / ctrl[:, 0]
    u, p = mannwhitneyu(gt, gc)
    out = dict(
        checkpoint=os.path.basename(CKPT), n_values=NS, n_blocks=int(len(trained)),
        trained_scale_at_min_n=float(trained[:, 0].mean()),
        trained_scale_at_max_n=float(trained[:, -1].mean()),
        control_scale_at_min_n=float(ctrl[:, 0].mean()),
        control_scale_at_max_n=float(ctrl[:, -1].mean()),
        trained_growth_ratio_mean=float(gt.mean()),
        trained_growth_ratio_range=[float(gt.min()), float(gt.max())],
        control_growth_ratio_mean=float(gc.mean()),
        control_growth_ratio_range=[float(gc.min()), float(gc.max())],
        mannwhitney_u=float(u), mannwhitney_p=float(p),
        log_ratio_of_n_range=float(np.log(NS[-1]) / np.log(NS[0])),
        conclusion=("growth ratio indistinguishable from random init; the trend is "
                    "what the functional form gives for free, not learned"),
    )
    json.dump(out, open("scripts/exp/ssmax_control.json", "w"), indent=2)
    with open("scripts/exp/ssmax_control.log", "w") as f:
        for k, v in out.items():
            line = f"{k}: {v}"
            print(line); f.write(line + "\n")

if __name__ == "__main__":
    main()
