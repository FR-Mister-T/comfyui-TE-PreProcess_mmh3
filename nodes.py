import logging
import os
import torch
import folder_paths
from comfy_api.latest import ComfyExtension, io
import nodes as comfy_nodes
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3ReferenceToVideo, temporal_shape
from .clip_shims import RecordingClip, PrecomputedMMH3Clip
from . import store

EntryType = io.Custom("MMH3_TE_ENTRY")
CATEGORY = "model/conditioning/minimax/precompute"
MAX_SAVE_INPUTS = 8


class _DummyVAE:
    """Stands in for the video VAE so the stock I2V node runs unchanged; its latents are discarded."""
    def encode(self, pixels):
        return torch.zeros(1)


def _te_info(clip):
    sd_keys = clip.cond_stage_model.state_dict().keys()
    quant = any(k.endswith(("weight_scale", "_codebook", "comfy_quant", "weight_s_channel")) for k in sd_keys)
    dtype = None
    for p in clip.cond_stage_model.parameters():
        if p.ndim == 2:
            dtype = str(p.dtype)
            break
    return {"te_dtype": dtype, "te_quantized": quant}


def _entries(rec, mode, prompt, params, label, inputs=()):
    if len(rec.records) != 1:
        raise RuntimeError("expected one encode, recorded %d" % len(rec.records))
    r = rec.records[0]
    info = _te_info(rec._clip)
    if info["te_quantized"]:
        logging.warning("MMH3 TE precompute: the connected text encoder is QUANTIZED, not full accuracy")
    return [{**r, "mode": mode, "prompt": prompt, "params": dict(params, label=label, **info), "inputs": list(inputs)}]


def _common_text_inputs():
    return [io.String.Input("label", default="", optional=True, tooltip="Free note stored with the entry")]


class MMH3TEPrecomputeI2V(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3TEPrecomputeI2V",
            display_name="MMH3 TE Precompute I2V / T2V",
            category=CATEGORY,
            description="Runs the text encoder exactly like 'MiniMax H3 Image to Video' (prompt + optional first/last frame). "
                        "width/height/length and the frames must match the generation workflow.",
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=1344, min=32, max=comfy_nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=768, min=32, max=comfy_nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
            ] + _common_text_inputs(),
            outputs=[EntryType.Output(display_name="entry")],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, length, first_frame=None, last_frame=None, label="") -> io.NodeOutput:
        rec = RecordingClip(clip)
        MiniMaxH3ImageToVideo.execute(rec, _DummyVAE(), prompt, width, height, length,
                                      first_frame=first_frame, last_frame=last_frame)
        params = {"width": width, "height": height, "length": length,
                  "first_frame": first_frame is not None, "last_frame": last_frame is not None}
        # the stock node only ever uses frame [0] of each keyframe input
        inputs = [("", k, v[:1]) for k, v in (("first_frame", first_frame), ("last_frame", last_frame)) if v is not None]
        return io.NodeOutput(_entries(rec, "i2v", prompt, params, label, inputs))


class MMH3TEPrecomputeRef2V(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        stock = MiniMaxH3ReferenceToVideo.define_schema()
        inputs = [i for i in stock.inputs if i.id not in ("vae", "audio_vae")]
        return io.Schema(
            node_id="MMH3TEPrecomputeRef2V",
            display_name="MMH3 TE Precompute Ref2V",
            category=CATEGORY,
            description="Runs the text encoder exactly like 'MiniMax H3 Reference to Video' (no VAE). Audio inputs only "
                        "add their <Audio j> label, but connect the same audios so the labels match.",
            inputs=inputs + _common_text_inputs(),
            outputs=[EntryType.Output(display_name="entry")],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", ref_images=None, ref_videos=None,
                ref_video_audios=None, ref_audios=None, label="") -> io.NodeOutput:
        rec = RecordingClip(clip)
        MiniMaxH3ReferenceToVideo.execute(rec, prompt, width, height, length, ref_image_size=ref_image_size,
                                          vae=None, audio_vae=None, ref_images=ref_images, ref_videos=ref_videos,
                                          ref_video_audios=ref_video_audios, ref_audios=ref_audios)
        params = {"width": width, "height": height, "length": length, "ref_image_size": ref_image_size}
        frame_count = temporal_shape(length)[0]
        inputs = []
        for group, d in (("ref_images", ref_images), ("ref_videos", ref_videos),
                         ("ref_video_audios", ref_video_audios), ("ref_audios", ref_audios)):
            for name, v in (d or {}).items():
                if v is None:
                    continue
                if group == "ref_images":
                    v = v[:1]               # stock node uses frame [0]
                elif group == "ref_videos":
                    v = v[:frame_count]     # stock node trims to the generation length (resize is per frame)
                inputs.append((group, name, v))
        return io.NodeOutput(_entries(rec, "ref2v", prompt, params, label, inputs))


class MMH3TEPrecomputeText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3TEPrecomputeText",
            display_name="MMH3 TE Precompute Text",
            category=CATEGORY,
            description="Same encode as CLIPTextEncode (e.g. the negative prompt).",
            inputs=[io.Clip.Input("clip"), io.String.Input("text", multiline=True, dynamic_prompts=True)] + _common_text_inputs(),
            outputs=[EntryType.Output(display_name="entry")],
        )

    @classmethod
    def execute(cls, clip, text, label="") -> io.NodeOutput:
        rec = RecordingClip(clip)
        rec.encode_from_tokens_scheduled(rec.tokenize(text))
        return io.NodeOutput(_entries(rec, "text", text, {}, label))


class MMH3Duration(io.ComfyNode):
    """Seconds -> MiniMax H3 frame count (24 fps, snapped up to the 17k+5 grid), like the video workflow's math node."""
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3Duration",
            display_name="MMH3 Duration",
            category=CATEGORY,
            description="Duration in seconds -> length in frames: max(5, round(s*24)) snapped up to 17k+5 "
                        "(5 s -> 124). Connect 'length' to the precompute nodes.",
            inputs=[io.Float.Input("duration", default=5.0, min=0.2, max=150.0, step=0.1, round=0.01,
                                   tooltip="Seconds at 24 fps (trained range is ~5-15 s)")],
            outputs=[io.Int.Output(display_name="length"), io.Float.Output(display_name="seconds",
                                                                         tooltip="Actual duration of 'length' frames")],
        )

    @classmethod
    def execute(cls, duration) -> io.NodeOutput:
        n = max(5, round(duration * 24))
        length = n + (5 - n % 17) % 17
        return io.NodeOutput(length, length / 24.0)


class MMH3TESave(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3TESave",
            display_name="MMH3 TE Save",
            category=CATEGORY,
            description="Writes all connected entries into one output/mmh3_te/<prefix>_NNNNN.mmh3te.safetensors file.",
            inputs=[io.String.Input("filename_prefix", default="mmh3_te")] +
                   [EntryType.Input("entry_%d" % i, optional=True) for i in range(1, MAX_SAVE_INPUTS + 1)],
            outputs=[io.String.Output(display_name="path")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, filename_prefix, **kwargs) -> io.NodeOutput:
        entries, seen = [], set()
        for i in range(1, MAX_SAVE_INPUTS + 1):
            for e in kwargs.get("entry_%d" % i) or []:
                if e["fingerprint"] in seen:
                    logging.warning("MMH3 TE Save: duplicate entry skipped (%r)", e["prompt"][:40])
                    continue
                seen.add(e["fingerprint"])
                entries.append(e)
        if not entries:
            raise ValueError("MMH3 TE Save: no entries connected")
        path = store.save(entries, filename_prefix)
        logging.info("MMH3 TE Save: %d entries -> %s", len(entries), path)
        return io.NodeOutput(path, ui={"text": [path]})


class MMH3TELoad(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3TELoad",
            display_name="MMH3 TE Load (precomputed CLIP)",
            category=CATEGORY,
            description="Outputs a CLIP stand-in for the stock MiniMax H3 nodes and CLIPTextEncode. It replays the "
                        "precomputed conditioning whose inputs match the request exactly; no text encoder is loaded.",
            inputs=[
                io.Combo.Input("file", options=store.list_files()),
                io.Boolean.Input("strict", default=True,
                                 tooltip="Error when no stored entry matches. Off: reuse the entry with the same prompt (or the first) and warn."),
            ],
            outputs=[io.Clip.Output(display_name="clip")],
        )

    @classmethod
    def fingerprint_inputs(cls, file, strict):
        path = folder_paths.get_full_path(store.FOLDER, file)
        return os.path.getmtime(path) if path else ""

    @classmethod
    def execute(cls, file, strict=True) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise(store.FOLDER, file)
        entries, info = store.load(path)
        for e in entries:
            if e["params"].get("te_quantized"):
                logging.warning("MMH3 TE Load: entry %r was encoded with a quantized text encoder", e["prompt"][:40])
        return io.NodeOutput(PrecomputedMMH3Clip(entries, info, file, strict))


# ---------------------------------------------------------------- replay (generation workflow) ----------
REPLAY_CATEGORY = "model/conditioning/minimax/precompute"


def _pick(file, mode, index):
    path = folder_paths.get_full_path_or_raise(store.FOLDER, file)
    entries, info = store.load(path)
    of_mode = [e for e in entries if e["mode"] == mode]
    if not of_mode:
        raise ValueError("MMH3: %s holds no %s entry (it has: %s)" % (file, mode, ", ".join(e["mode"] for e in entries)))
    if index >= len(of_mode):
        raise ValueError("MMH3: %s holds %d %s entries, index %d requested" % (file, len(of_mode), mode, index))
    e = of_mode[index]
    if not e["has_inputs"]:
        raise ValueError("MMH3: %s was made before the original inputs were stored; re-run the precompute "
                         "workflow (or use MMH3 TE Load and retype the inputs)" % file)
    if e["params"].get("te_quantized"):
        logging.warning("MMH3: entry %r was encoded with a quantized text encoder", e["prompt"][:40])
    return e, PrecomputedMMH3Clip([e], info, file, strict=True)


def _kwargs(e):
    kw = {}
    for group, name, v in e["inputs"]:
        if group:
            kw.setdefault(group, {})[name] = v
        else:
            kw[name] = v
    return kw


def _file_input():
    return io.Combo.Input("file", options=store.list_files(),
                          tooltip="A file written by MMH3 TE Save (output/mmh3_te). It carries the prompt, sizes and images.")


def _index_input(mode):
    return io.Int.Input("index", default=0, min=0, max=63,
                        tooltip="Which %s entry of the file (0 = first), when it holds several" % mode)


def _mtime(file):
    path = folder_paths.get_full_path(store.FOLDER, file)
    return os.path.getmtime(path) if path else ""


class MMH3PrecomputedI2V(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3PrecomputedI2V",
            display_name="MMH3 Precomputed Image to Video",
            category=REPLAY_CATEGORY,
            description="Replaces 'MiniMax H3 Image to Video' + its text encoder. Everything (prompt, width, height, "
                        "length, first/last frame) comes from the precompute file; only the VAE is needed here.",
            inputs=[_file_input(), io.Vae.Input("vae"), _index_input("I2V/T2V")],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(),
                     io.String.Output(display_name="prompt"), io.Int.Output(display_name="width"),
                     io.Int.Output(display_name="height"), io.Int.Output(display_name="length"),
                     io.Image.Output(display_name="first_frame"), io.Image.Output(display_name="last_frame")],
        )

    @classmethod
    def fingerprint_inputs(cls, file, vae, index=0):
        return _mtime(file)

    @classmethod
    def execute(cls, file, vae, index=0) -> io.NodeOutput:
        e, clip = _pick(file, "i2v", index)
        p, kw = e["params"], _kwargs(e)
        cond, latent = MiniMaxH3ImageToVideo.execute(clip, vae, e["prompt"], p["width"], p["height"], p["length"], **kw).args
        return io.NodeOutput(cond, latent, e["prompt"], p["width"], p["height"], p["length"],
                             kw.get("first_frame"), kw.get("last_frame"))


class MMH3PrecomputedRef2V(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3PrecomputedRef2V",
            display_name="MMH3 Precomputed Reference to Video",
            category=REPLAY_CATEGORY,
            description="Replaces 'MiniMax H3 Reference to Video' + its text encoder. Prompt, sizes and every reference "
                        "image/video/audio come from the precompute file; connect the VAEs for the reference latents.",
            inputs=[_file_input(),
                    io.Vae.Input("vae", optional=True, tooltip="Video VAE (as on the stock node)"),
                    io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE (as on the stock node)"),
                    _index_input("Ref2V")],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(),
                     io.String.Output(display_name="prompt"), io.Int.Output(display_name="width"),
                     io.Int.Output(display_name="height"), io.Int.Output(display_name="length")],
        )

    @classmethod
    def fingerprint_inputs(cls, file, vae=None, audio_vae=None, index=0):
        return _mtime(file)

    @classmethod
    def execute(cls, file, vae=None, audio_vae=None, index=0) -> io.NodeOutput:
        e, clip = _pick(file, "ref2v", index)
        p = e["params"]
        cond, latent = MiniMaxH3ReferenceToVideo.execute(
            clip, e["prompt"], p["width"], p["height"], p["length"], ref_image_size=p["ref_image_size"],
            vae=vae, audio_vae=audio_vae, **_kwargs(e)).args
        return io.NodeOutput(cond, latent, e["prompt"], p["width"], p["height"], p["length"])


class MMH3PrecomputedText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3PrecomputedText",
            display_name="MMH3 Precomputed Text (negative)",
            category=REPLAY_CATEGORY,
            description="Replaces CLIPTextEncode for a text entry of the precompute file (e.g. the negative).",
            inputs=[_file_input(), _index_input("text")],
            outputs=[io.Conditioning.Output(), io.String.Output(display_name="text")],
        )

    @classmethod
    def fingerprint_inputs(cls, file, index=0):
        return _mtime(file)

    @classmethod
    def execute(cls, file, index=0) -> io.NodeOutput:
        e, clip = _pick(file, "text", index)
        return io.NodeOutput(clip.encode_from_tokens_scheduled(clip.tokenize(e["prompt"])), e["prompt"])


class MMH3TEExtension(ComfyExtension):
    async def get_node_list(self):
        return [MMH3Duration, MMH3TEPrecomputeI2V, MMH3TEPrecomputeRef2V, MMH3TEPrecomputeText, MMH3TESave, MMH3TELoad,
                MMH3PrecomputedI2V, MMH3PrecomputedRef2V, MMH3PrecomputedText]
