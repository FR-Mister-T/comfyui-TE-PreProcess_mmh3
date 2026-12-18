# comfyui-TE-PreProcess_mmh3

Precompute MiniMax H3 text-encoder conditioning once, at full precision, then replay it in the video
workflow without loading any text encoder.
This mostly to create a robust A/B workflow to have solid and fair comparison between models and lora

## Install
Clone into `ComfyUI/custom_nodes/` and restart ComfyUI. No extra dependencies. Needs a ComfyUI build with the native
MiniMax H3 nodes (`comfy_extras/nodes_minimax_h3.py`) and the text encoder
[`qwen3vl_32b_minimax_h3_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/text_encoders) in
`models/text_encoders/`. Precompute files go to `output/mmh3_te/`.

## Why
The H3 encoder is Qwen3-VL-32B cut to 50 layers (`qwen3vl_32b_minimax_h3_bf16.safetensors`, 51.5 GB, bf16 =
the native precision, bit-identical to MiniMaxAI's release for layers 0-49 + vision tower). That file is too big
to sit next to the DiT. Precomputing separates the two jobs.

## What the encoder actually sees
| Input | Through Qwen3-VL? |
|---|---|
| prompt text | yes (raw text, no chat template) |
| I2V first/last frame | yes, **after resizing to width x height** |
| Ref2V reference images | yes, resized from width/height + `ref_image_size` |
| Ref2V reference videos | yes, frames at 2 fps, trimmed by `length` |
| audio (ref or soundtrack) | **no**, only an `<Audio n>: ` label (count/order matter) |
| VAE latents (keyframes, refs, audio) | no, stay in the video workflow |

## Nodes
- **MMH3 Duration**: seconds -> `length` frames, max(5, round(s*24)) snapped up to 17k+5 (5 s -> 124), the same as the video workflow's Math Expression. Wired to both precompute nodes.
- **MMH3 TE Precompute I2V / T2V**: the same TE path as `MiniMax H3 Image to Video` (it runs the stock node with a dummy VAE).
- **MMH3 TE Precompute Ref2V**: the same TE path as `MiniMax H3 Reference to Video` (the stock node with no VAE).
- **MMH3 TE Precompute Text**: the same as `CLIPTextEncode` (for example a negative prompt).
- **MMH3 TE Save**: writes up to 8 entries to `output/mmh3_te/<prefix>_NNNNN.mmh3te.safetensors`.
- **MMH3 Precomputed Image to Video** (file, vae, index): replaces `MiniMax H3 Image to Video` **and** its text encoder.
  The file carries the prompt, width, height, length and first/last frames (stored losslessly), so the node rebuilds the
  exact stock call: outputs positive, LATENT, plus prompt/width/height/length/first_frame/last_frame for other nodes.
- **MMH3 Precomputed Reference to Video** (file, vae, audio_vae, index): the same for `MiniMax H3 Reference to Video`;
  ref images, ref videos (trimmed to the generation length) and their audio are stored in the file.
- **MMH3 Precomputed Text** (file, index): the negative (or any text entry) as CONDITIONING + its text.
- **MMH3 TE Load (precomputed CLIP)**: low-level alternative. A CLIP stand-in for the stock nodes; each `tokenize` call
  is fingerprinted and answered with the matching entry, so the inputs must be retyped identically (`strict` errors
  otherwise). Files from before the inputs were stored only work here.

`index` picks among entries of the same kind in one file (0 = first).

## Workflows
- `workflows/mmh3_te_precompute.json`: CLIPLoader(bf16) -> I2V/T2V, Ref2V and Text precompute nodes -> Save, with
  ResolutionSelector for width/height, MMH3 Duration for length and two LoadImage nodes (set your own images).
- `workflows/video_minimax_h3_t2v_precomputed_te.json`: the t2v/fl2va workflow with MMH3 Precomputed Image to Video
  in the subgraph. Only `precomputed_te`, seed and model choices remain; prompt, frames, size and duration come from the file.
- `workflows/video_minimax_h3_ref2v_precomputed_te.json`: the same graph with MMH3 Precomputed Reference to Video (video +
  audio VAE wired for the reference latents). Needs a file with a Ref2V entry. Native model: `minimax_h3_ref2va_*` from
  Comfy-Org/MiniMax-H3; the default is the local fl2va-based Sparseref15 hybrid.

## Rules
Set the final prompt, sizes, length and references in the precompute workflow: the video workflow takes them from the
file.

**LoRAs:** diffusion-model LoRAs (turbo/distill, style, character...) are unaffected. Load them on the MODEL in the
video workflow as usual (`LoraLoaderModelOnly`, or `LoraLoader` with the MMH3 TE Load clip: its clip side is a no-op).
Only a LoRA that also carries **text-encoder** weights would change the conditioning; those weights must be applied
to the CLIP in the precompute workflow, before encoding. Hooks / scheduled LoRAs on the text encoder are not supported.
