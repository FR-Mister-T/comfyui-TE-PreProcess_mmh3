"""comfyui-TE-PreProcess_mmh3: precompute MiniMax H3 text-encoder conditioning once, replay it later."""
from .store import register_folder
from .nodes import MMH3TEExtension

register_folder()


async def comfy_entrypoint() -> MMH3TEExtension:
    return MMH3TEExtension()
