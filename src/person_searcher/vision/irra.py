"""IRRA (CVPR 2023) text-to-person retrieval weights as a TextImageEmbedder.

IRRA fine-tunes CLIP ViT-B/16 on CUHK-PEDES (pedestrian crops with English
descriptions) at 384 x 128 input.  Retrieval uses only its CLIP backbone: the
image CLS token and the text EOT token after ln_post/ln_final and projection,
L2-normalised - the same computation as open_clip's ViT-B-16 (QuickGELU), so
the weights are loaded into an open_clip model and none of IRRA's code is run.

    "Model & log for CUHK-PEDES" from https://github.com/anosorae/IRRA (MIT)
    -> artifacts/third_party/irra_ckpt/best.pth

The checkpoint is read with ``weights_only=True`` (tensors only).
"""

from pathlib import Path
from typing import List, Optional

DEFAULT_CHECKPOINT = Path("artifacts/third_party/irra_ckpt/best.pth")
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


class IRRAEmbedder:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device: str = "cpu", image_size=(384, 128)) -> None:
        self.checkpoint, self.device, self.image_size = Path(checkpoint), device, tuple(image_size)
        self.cache_key = f"irra:{self.checkpoint.parent.name}"
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import open_clip
        import torch
        from torchvision import transforms as T

        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)["model"]
        backbone = {k[len("base_model."):]: v.float() for k, v in state.items() if k.startswith("base_model.")}
        model = open_clip.create_model("ViT-B-16-quickgelu", pretrained=None, force_image_size=self.image_size)
        missing, unexpected = model.load_state_dict(backbone, strict=False)
        if set(missing) - {"logit_scale"} or unexpected:
            raise RuntimeError(f"IRRA checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
        model.eval().to(self.device)
        self._torch, self._model = torch, model
        self._tokenizer = open_clip.get_tokenizer("ViT-B-16-quickgelu")
        self._transform = T.Compose([T.Resize(self.image_size), T.ToTensor(), T.Normalize(MEAN, STD)])

    def embed_text(self, text: str) -> List[float]:
        self._load()
        with self._torch.no_grad():
            feature = self._model.encode_text(self._tokenizer([text]).to(self.device)).float()
            feature = feature / feature.norm(dim=-1, keepdim=True)
        return feature[0].cpu().tolist()

    def embed_image(self, image_path: Path) -> List[float]:
        self._load()
        from PIL import Image

        image = self._transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            feature = self._model.encode_image(image).float()
            feature = feature / feature.norm(dim=-1, keepdim=True)
        return feature[0].cpu().tolist()


def make_embedder(spec: str, device: str = "cpu", pretrained: Optional[str] = None):
    """'irra' -> IRRAEmbedder; anything else -> OpenCLIPEmbedder(spec, pretrained)."""

    if spec == "irra":
        return IRRAEmbedder(device=device)
    from person_searcher.vision.multimodal import OpenCLIPEmbedder

    return OpenCLIPEmbedder(model_name=spec, pretrained=pretrained, device=device)
