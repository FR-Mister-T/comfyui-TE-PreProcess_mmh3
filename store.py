"""On-disk format: ComfyUI/output/mmh3_te/<name>.mmh3te.safetensors

tensors:  e{i}.cond  [1,T,5120] fp32 ;  e{i}.x.<key>  every tensor of the pooled dict (minimax_token_tags, ...)
          e{i}.in{j}  the original node inputs (images uint8 when lossless, else as given; audio waveforms)
metadata: {"mmh3te": "1", "entries": json [ {fingerprint, mode, prompt, params, refs, tokens, extras_json, inputs} ], "info": json}
          inputs = [ {group, name, kind: image|audio, enc: u8|raw, sample_rate} ] in the original order, so the
          replay nodes can rebuild the exact stock-node call without the user retyping anything.
"""
import json
import os
import subprocess
import torch
import folder_paths
import comfy.utils

FOLDER = "mmh3_te"
SUFFIX = ".mmh3te.safetensors"


def te_dir():
    d = os.path.join(folder_paths.get_output_directory(), FOLDER)
    os.makedirs(d, exist_ok=True)
    return d


def register_folder():
    d = te_dir()
    if FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[FOLDER] = ([d], {".safetensors"})
    elif d not in folder_paths.folder_names_and_paths[FOLDER][0]:
        folder_paths.folder_names_and_paths[FOLDER][0].append(d)


def list_files():
    try:
        return sorted(f for f in folder_paths.get_filename_list(FOLDER) if f.endswith(SUFFIX))
    except Exception:
        return []


def _comfy_commit():
    try:
        root = os.path.dirname(os.path.abspath(folder_paths.__file__))
        return subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def _pack_image(x):
    x = x.detach().to("cpu").contiguous().clone()   # same tensor may feed several slots
    if x.dtype == torch.float32:
        u8 = (x * 255).round().clamp(0, 255).to(torch.uint8)
        if torch.equal(u8.float() / 255, x):   # what LoadImage / video loaders produce: exact round trip
            return u8, "u8"
    return x, "raw"


def _unpack_image(t, enc):
    return t.float() / 255 if enc == "u8" else t


def save(entries, prefix, info=None):
    tensors, meta_entries = {}, []
    for i, e in enumerate(entries):
        tensors["e%d.cond" % i] = e["cond"].detach().to("cpu").contiguous()
        jextras = {}
        for k, v in e["extras"].items():
            if torch.is_tensor(v):
                tensors["e%d.x.%s" % (i, k)] = v.detach().to("cpu").contiguous()
            else:
                jextras[k] = v  # must be JSON-able (None, numbers, strings)
        jinputs = []
        for j, (group, name, v) in enumerate(e.get("inputs") or []):
            if torch.is_tensor(v):
                tensors["e%d.in%d" % (i, j)], enc = _pack_image(v)
                jinputs.append({"group": group, "name": name, "kind": "image", "enc": enc})
            else:  # ComfyUI AUDIO dict
                tensors["e%d.in%d" % (i, j)] = v["waveform"].detach().to("cpu").contiguous().clone()
                jinputs.append({"group": group, "name": name, "kind": "audio", "sample_rate": int(v["sample_rate"])})
        meta_entries.append({k: e[k] for k in ("fingerprint", "mode", "prompt", "params", "refs")} |
                            {"tokens": int(e["cond"].shape[1]), "extras_json": jextras, "inputs": jinputs})
    info = dict(info or {}, comfyui_commit=_comfy_commit())
    meta = {"mmh3te": "1", "entries": json.dumps(meta_entries), "info": json.dumps(info)}

    d = te_dir()
    base = os.path.basename(prefix) or "mmh3_te"
    sub = os.path.dirname(prefix)
    if sub:
        d = os.path.join(d, sub)
        os.makedirs(d, exist_ok=True)
    n = 1
    while os.path.exists(os.path.join(d, "%s_%05d%s" % (base, n, SUFFIX))):
        n += 1
    path = os.path.join(d, "%s_%05d%s" % (base, n, SUFFIX))
    comfy.utils.save_torch_file(tensors, path, metadata=meta)
    return path


def load(path):
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("mmh3te") != "1":
            raise ValueError("%s is not an MMH3 TE precompute file" % path)
        entries = json.loads(meta["entries"])
        info = json.loads(meta.get("info", "{}"))
        keys = list(f.keys())
        for i, e in enumerate(entries):
            e["cond"] = f.get_tensor("e%d.cond" % i)
            extras = dict(e.pop("extras_json", {}))
            pre = "e%d.x." % i
            for k in keys:
                if k.startswith(pre):
                    extras[k[len(pre):]] = f.get_tensor(k)
            e["extras"] = extras
            e["has_inputs"] = "inputs" in e   # files written before v1.1 hold only the conditioning
            loaded = []
            for j, d in enumerate(e.get("inputs", [])):
                t = f.get_tensor("e%d.in%d" % (i, j))
                v = _unpack_image(t, d["enc"]) if d["kind"] == "image" else {"waveform": t, "sample_rate": d["sample_rate"]}
                loaded.append((d["group"], d["name"], v))
            e["inputs"] = loaded
    return entries, info
