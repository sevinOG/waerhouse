"""LatentSync 1.6 lip sync for Waerhouse (inference only), vendored and trimmed.

Where the pieces come from, and their licences:

* `model/` is LatentSync's 3D UNet (https://github.com/bytedance/LatentSync, Apache-2.0, see LICENSE-LatentSync.txt),
  itself adapted from diffusers (Apache-2.0) and AnimateDiff (Apache-2.0). Changed for Waerhouse: the training-only
  logging helper import is gone; nothing else in the network is touched.
* `whisper_encoder.py` is the audio encoder of OpenAI's Whisper (MIT) as LatentSync uses it (the per-layer encoder
  outputs, MuseTalk-style), with ffmpeg reading the sound instead of ffmpeg-python, decord or torchaudio.
* `faces.py` runs InsightFace's SCRFD detector and 2D-106 landmark model (the buffalo_l ONNX files) straight through
  onnxruntime, without the insightface package. The InsightFace model files are released for non-commercial research
  use; they are downloaded only when the user presses the lip-sync model's Download button.
* `pipeline.py` is LatentSync's LipsyncPipeline and AlignRestore rewritten without kornia, decord, OpenCV or the
  DiffusionPipeline base class: the same steps (affine-aligned 512 px faces, a fixed mouth mask, 16 frames per pass,
  DDIM, classifier-free guidance on the audio, the mouth pasted back with a feathered mask).
* `mask.png` is LatentSync's mouth mask; `mel_filters.npz` is Whisper's mel filter bank (MIT).

The model weights (ByteDance/LatentSync-1.6) carry the licence on their model card (CreativeML OpenRAIL++-M); the VAE
is stabilityai/sd-vae-ft-mse (MIT).
"""
