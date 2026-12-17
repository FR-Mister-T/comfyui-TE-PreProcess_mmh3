"""Fingerprint of a clip.tokenize(...) call: identical for the precompute and the generation side.

Everything the MiniMax H3 tokenizer turns into tokens is hashed: the text, the picture label,
each vision tensor (shape + 8-bit quantized pixels, stable across devices and tiny float noise),
and the kind / order / timestamps of minimax_ref_items. Audio refs only contribute their position.
"""
import hashlib
import json
import torch


def _tensor_bytes(t):
    t = t.detach().to("cpu", torch.float32)
    q = (t.clamp(0, 1) * 255).round().to(torch.uint8).contiguous()
    return str(tuple(t.shape)).encode() + q.numpy().tobytes()


def _summarize(text, images, ref_items):
    parts = []
    for img in images or []:
        parts.append("image%s" % list(img.shape[1:3]))
    for it in ref_items or []:
        if it["type"] == "audio":
            parts.append("audio")
        else:
            parts.append("%s%s" % (it["type"], list(it["data"].shape[:3])))
    return parts


def fingerprint(text, images=None, minimax_ref_items=None, picture_label=None, **other):
    h = hashlib.sha256()
    h.update(b"text\0" + (text or "").encode("utf-8"))
    h.update(b"label\0" + repr(picture_label).encode())
    for img in images or []:
        h.update(b"img\0" + _tensor_bytes(img))
    for it in minimax_ref_items or []:
        h.update(b"item\0" + it["type"].encode())
        if "data" in it:
            h.update(_tensor_bytes(it["data"]))
        if it.get("timestamps") is not None:
            h.update(json.dumps([float(x) for x in it["timestamps"]]).encode())
    # any other tokenizer kwargs (tokenizer_options, ...) must also match
    extra = {k: v for k, v in other.items() if k != "return_word_ids"}
    if extra:
        h.update(b"kw\0" + repr(sorted(extra.items(), key=lambda kv: kv[0])).encode())
    return h.hexdigest(), _summarize(text, images, minimax_ref_items)
