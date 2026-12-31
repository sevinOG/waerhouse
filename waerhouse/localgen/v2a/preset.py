"""Video-to-audio (MMAudio) model preset, kept inside waerhouse.localgen.v2a so public builds exclude it."""

from __future__ import annotations

# MMAudio (large, 44.1 kHz, v2): watches a clip and makes the matching sound. Downloaded only when the user presses
# its Download button; the files below are the only ones read (no 20 GB training checkpoints, no duplicate copies).
# Licences: the MMAudio weights are CC-BY-NC 4.0 (non-commercial); the CLIP text/image model is Apple's research licence.
AUDIO_PRESETS = {
    "mmaudio": {
        "id": "mmaudio",
        "label": "MMAudio (adds sound to a video)",
        "family": "mmaudio",
        "repo": "hkchengrex/MMAudio",
        "extra_repos": ["apple/DFN5B-CLIP-ViT-H-14-384", "nvidia/bigvgan_v2_44khz_128band_512x"],
        "patterns": {
            "hkchengrex/MMAudio": [
                "weights/mmaudio_large_44k_v2.pth",
                "ext_weights/v1-44.pth",
                "ext_weights/synchformer_state_dict.pth",
            ],
            "apple/DFN5B-CLIP-ViT-H-14-384": [
                "config.json", "pytorch_model.bin", "merges.txt", "vocab.json", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json",
            ],
            "nvidia/bigvgan_v2_44khz_128band_512x": ["bigvgan_generator.pt", "config.json"],
        },
        "repo_gb": {
            "hkchengrex/MMAudio": 5.86,
            "apple/DFN5B-CLIP-ViT-H-14-384": 3.68,
            "nvidia/bigvgan_v2_44khz_128band_512x": 0.46,
        },
        "size_gb": 10.0,
        "vram_gb": 6.0,  # about 6 GB with the weights in half precision
        "max_window_s": 8.0,  # what the model was trained on; longer clips are done window by window
        "steps": 25,
        "cfg": 4.5,
    },
}
AUDIO_NONE = "none"
DEFAULT_AUDIO = "mmaudio"
