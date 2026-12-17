"""CLIP stand-ins.

RecordingClip  wraps the real encoder on the precompute side and captures (fingerprint, cond).
PrecomputedMMH3Clip  replaces the encoder on the generation side and replays the stored cond
for the fingerprint the stock node's tokenize(...) call produces.
"""
import logging
import torch
from .fingerprint import fingerprint


class RecordingClip:
    def __init__(self, clip):
        self._clip = clip
        self.records = []  # [{"fingerprint", "refs", "cond", "extras"}]
        self._pending = None

    def __getattr__(self, name):
        return getattr(self._clip, name)

    def tokenize(self, text, return_word_ids=False, **kwargs):
        fkw = dict(kwargs)
        opts = getattr(self._clip, "tokenizer_options", {}) or {}
        if opts:  # same merge comfy.sd.CLIP.tokenize does
            fkw["tokenizer_options"] = {**opts, **kwargs.get("tokenizer_options", {})}
        fp, refs = fingerprint(text, **fkw)
        self._pending = {"fingerprint": fp, "refs": refs}
        return self._clip.tokenize(text, return_word_ids, **kwargs)

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict={}, show_pbar=True):
        if self._clip.patcher.forced_hooks is not None:
            raise ValueError("MMH3 TE precompute: CLIP hooks / scheduled LoRA are not supported")
        out = self._clip.encode_from_tokens_scheduled(tokens, unprojected=unprojected, add_dict=add_dict, show_pbar=show_pbar)
        if self._pending is None:
            raise RuntimeError("encode without a preceding tokenize")
        if len(out) != 1:
            raise ValueError("MMH3 TE precompute expects exactly one conditioning entry, got %d" % len(out))
        cond, extras = out[0]
        rec = dict(self._pending, cond=cond, extras={k: v for k, v in extras.items() if k not in add_dict})
        self.records.append(rec)
        self._pending = None
        return out


def _describe(e):
    p = e.get("params", {})
    geo = "x".join(str(p[k]) for k in ("width", "height", "length") if k in p)
    prompt = (e.get("prompt") or "").replace("\n", " ")
    prompt = prompt[:60] + ("..." if len(prompt) > 60 else "")
    return "[%s %s refs=%s T=%s] %r" % (e.get("mode"), geo or "-", e.get("refs"), e.get("tokens"), prompt)


class _NullPatcher:
    """Enough of a ModelPatcher for LoraLoader's metadata call; there are no weights to patch."""
    forced_hooks = None

    def set_attachments(self, *a, **k):
        pass

    def get_attachment(self, *a, **k):
        return None


class PrecomputedMMH3Clip:
    """Duck-typed comfy.sd.CLIP. Only tokenize -> encode paths are supported."""
    patcher = _NullPatcher()
    cond_stage_model = torch.nn.Module()   # no weights: LoRA key mapping finds no text-encoder keys
    use_clip_schedule = False
    apply_hooks_to_conds = None
    layer_idx = None

    def __init__(self, entries, info, name, strict=True):
        self.entries = entries
        self.info = info
        self.name = name
        self.strict = strict
        self.by_fp = {e["fingerprint"]: e for e in entries}
        self.tokenizer_options = {}

    # --- harmless CLIP API surface ---
    def clone(self):
        return self

    def load_model(self, *a, **k):
        return None

    def get_key_patches(self):
        return {}

    def clip_layer(self, layer_idx):
        if layer_idx is not None:
            logging.warning("MMH3 TE Load: clip_layer(%s) ignored, the stored conditioning is fixed", layer_idx)

    def set_tokenizer_option(self, name, value):
        self.tokenizer_options[name] = value

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        # A model+clip LoraLoader also hands the clip the LoRA's diffusion-model patches. Diffusion LoRAs
        # (turbo, style, character...) are applied to MODEL as usual; nothing here can change the
        # precomputed conditioning, so the clip side is a no-op.
        if patches and strength_patch != 0:
            logging.info("MMH3: LoRA clip strength ignored: the text encoding is precomputed "
                         "(apply text-encoder LoRAs in the precompute workflow)")
        return []

    def encode(self, text):
        return self.encode_from_tokens(self.tokenize(text))

    # --- the real work ---
    def tokenize(self, text, return_word_ids=False, **kwargs):
        if self.tokenizer_options:
            kwargs["tokenizer_options"] = {**self.tokenizer_options, **kwargs.get("tokenizer_options", {})}
        fp, refs = fingerprint(text, **kwargs)
        return {"__mmh3te__": True, "fingerprint": fp, "refs": refs, "prompt": text}

    def _lookup(self, tokens):
        if not (isinstance(tokens, dict) and tokens.get("__mmh3te__")):
            raise ValueError("MMH3 TE Load: tokens were not produced by this loader's tokenize()")
        e = self.by_fp.get(tokens["fingerprint"])
        if e is not None:
            return e
        stored = "\n".join("  " + _describe(x) for x in self.entries)
        want = "  prompt %r, vision/refs %s" % ((tokens["prompt"] or "")[:60], tokens["refs"])
        msg = ("MMH3 TE Load (%s): no precomputed entry matches this request.\nrequested:\n%s\nstored:\n%s\n"
               "The prompt, width, height, length, ref_image_size and every reference image/video "
               "(and the number/order of audio refs) must be identical to the precompute run."
               % (self.name, want, stored))
        if self.strict:
            raise ValueError(msg)
        same_prompt = [x for x in self.entries if x.get("prompt") == tokens["prompt"]]
        e = (same_prompt or self.entries)[0]
        logging.warning(msg + "\nstrict is off: using " + _describe(e))
        return e

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict={}, show_pbar=True):
        e = self._lookup(tokens)
        extras = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in e["extras"].items()}
        extras.update(add_dict)
        return [[e["cond"].clone(), extras]]

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        e = self._lookup(tokens)
        cond = e["cond"].clone()
        pooled = e["extras"].get("pooled_output")
        if return_dict:
            out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in e["extras"].items()}
            out["cond"] = cond
            return out
        if return_pooled:
            return cond, pooled
        return cond
