r"""Construct within-tensor shuffled checkpoints for TabICLv2 and Mitra.

Each shuffled tensor retains its value multiset and Frobenius norm;
operator norms can change. The trunk scopes differ:
  TabICLv2: icl_predictor.tf_icl.blocks.* (240 tensors).
  Mitra: layers.* (384 tensors, the entire Tab2D transformer).
The TabICLv2 full-scope option also permutes the other floating tensors.

Tensor equality and serialized-file hashes are separate checks; equivalent
state dictionaries need not produce byte-identical checkpoint files.
TabFM controls are constructed in memory by influence_decay_tabfm.py.

    python scripts/exp/make_shuffled_checkpoints.py --model tabicl
    python scripts/exp/make_shuffled_checkpoints.py --model mitra
    python scripts/exp/make_shuffled_checkpoints.py --model tabicl --verify"""
from __future__ import annotations
import argparse, glob, hashlib, os
import torch

TABICL_OUT = "scripts/exp/tabicl_v2_shuffled_trunk.ckpt"
TABICL_FULL_OUT = "scripts/exp/tabicl_v2_shuffled_full.ckpt"
MITRA_OUT = "scripts/exp/mitra_shuffled_trunk.safetensors"
TABICL_PREFIX = "icl_predictor.tf_icl.blocks."
MITRA_PREFIX = "layers."


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def permute_within(t, gen):
    flat = t.reshape(-1)
    return flat[torch.randperm(flat.numel(), generator=gen)].reshape(t.shape)


def build_tabicl(seed, out, scope="trunk"):
    r"""Shuffle ICL-block tensors with scope="trunk", or all floating tensors with scope="full"."""
    src = glob.glob(os.path.expanduser(
        "<HF_CACHE>/hub/models--jingang--TabICL/snapshots/*/"
        "tabicl-classifier-v2-20260212.ckpt"))[0]
    obj = torch.load(src, map_location="cpu", weights_only=False)
    sd = obj["state_dict"]
    gen = torch.Generator().manual_seed(seed)
    n = 0
    for k, v in sd.items():
        in_scope = (scope == "full") or k.startswith(TABICL_PREFIX)
        if in_scope and torch.is_floating_point(v) and v.numel() > 1:
            sd[k] = permute_within(v, gen)
            n += 1
    torch.save(obj, out)
    return n, src


def build_mitra(seed, out):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file
    src = hf_hub_download(repo_id="autogluon/mitra-classifier", filename="model.safetensors")
    sd = load_file(src)
    gen = torch.Generator().manual_seed(seed)
    n = 0
    for k in list(sd):
        v = sd[k]
        if k.startswith(MITRA_PREFIX) and torch.is_floating_point(v) and v.numel() > 1:
            sd[k] = permute_within(v, gen)
            n += 1
    save_file(sd, out)
    return n, src


def build_mitra_interp(alpha, out, shuf_path=MITRA_OUT):
    """Witness path (preregister_c5_witness_2026-08-11.md): per-tensor
    convex mix theta(a) = (1-a)*trained + a*shuffled between the trained HF
    checkpoint and the existing shuffled control. Pure tensor arithmetic: no
    gradients, no data. Gates, enforced here: identical key sets; every
    tensor OUTSIDE layers.* must be bitwise-identical between the endpoints
    (the pair differs only in the shuffled scope); a = 0 and a = 1 must
    reproduce the endpoints exactly (torch.equal), checked on every build
    via throwaway mixes."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file
    src = hf_hub_download(repo_id="autogluon/mitra-classifier", filename="model.safetensors")
    tr, sh = load_file(src), load_file(shuf_path)
    if set(tr) != set(sh):
        raise SystemExit("key sets differ between trained and shuffled")
    mixed, n = {}, 0
    for k, t in tr.items():
        s = sh[k]
        if not k.startswith(MITRA_PREFIX) or not torch.is_floating_point(t) or t.numel() <= 1:
            if not torch.equal(t, s):
                raise SystemExit(f"out-of-scope tensor differs between endpoints: {k}")
            mixed[k] = t
            continue
        if not (torch.equal((1.0 - 0.0) * t + 0.0 * s, t)
                and torch.equal((1.0 - 1.0) * t + 1.0 * s, s)):
            raise SystemExit(f"endpoint reconstruction failed at {k}")
        mixed[k] = (1.0 - alpha) * t + alpha * s
        n += 1
    save_file(mixed, out)
    return n, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tabicl", "mitra"], required=True)
    ap.add_argument("--scope", choices=["trunk", "full"], default="trunk",
                    help="tabicl only: trunk = ICL blocks (existing control); "
                         "full = every floating tensor (G8 arm)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--interpolate", type=float, default=None,
                    help="mitra only: build theta(a) = (1-a)*trained + "
                         "a*shuffled instead of a shuffled control "
                         "(witness path)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify", action="store_true",
                    help="rebuild to a temp path and compare against the existing file")
    a = ap.parse_args()
    if a.interpolate is not None:
        if a.model != "mitra":
            raise SystemExit("--interpolate is mitra-only")
        out = a.out or f"scripts/exp/mitra_interp_a{int(round(a.interpolate*1000)):03d}.safetensors"
        n, src = build_mitra_interp(a.interpolate, out)
        print(f"[mitra] source={src}")
        print(f"[mitra] interpolated {n} layers.* tensors at a={a.interpolate} -> {out}")
        print(f"[mitra] sha256={sha256(out)}")
        return
    if a.model == "tabicl":
        default_out = TABICL_FULL_OUT if a.scope == "full" else TABICL_OUT
    else:
        default_out = MITRA_OUT
    out = a.out or (default_out + ".rebuild" if a.verify else default_out)
    if a.model == "tabicl":
        n, src = build_tabicl(a.seed, out, scope=a.scope)
    else:
        n, src = build_mitra(a.seed, out)
    scope = a.scope if a.model == "tabicl" else "trunk"
    print(f"[{a.model}] source={src}")
    print(f"[{a.model}] permuted {n} tensors, scope={scope} (seed {a.seed}) -> {out}")
    print(f"[{a.model}] sha256={sha256(out)}")
    if a.verify and os.path.exists(default_out):
        same = sha256(out) == sha256(default_out)
        print(f"[{a.model}] matches existing {default_out}: {same}")
        if not same:
            print("  (torch.save/safetensors serialisation is not guaranteed "
                  "byte-stable across versions; compare tensor values instead)")


if __name__ == "__main__":
    main()
