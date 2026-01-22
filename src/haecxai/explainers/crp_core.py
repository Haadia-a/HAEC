from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

from zennit.composites import EpsilonPlusFlat
from zennit.canonizers import SequentialMergeBatchNorm
from crp.attribution import CondAttribution
from crp.concepts import ChannelConcept
from crp.helper import get_layer_names
from crp.image import imgify


Tensor = torch.Tensor
PathLike = Union[str, Path]



# Configuration dataclass
@dataclass
class CRPConfig:

    image_size: Tuple[int, int] = (512, 512)
    mean: Sequence[float] = (0.4045, 0.4143, 0.4043)
    std: Sequence[float] = (0.2852, 0.2935, 0.2993)
    target_class: int = 0
    default_layer_name: Optional[str] = None
    top_k: int = 5


# CRP Explainer
class CRPExplainer:

    # High-level interface around CRP for a given PyTorch model.
    def __init__(
        self,
        model: nn.Module,
        device: Optional[Union[str, torch.device]] = None,
        config: Optional[CRPConfig] = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device or self._infer_device(model))
        self.model.to(self.device)
        self.model.eval()

        self.config = config or CRPConfig()

        self.transform = transforms.Compose(
            [
                transforms.Resize(self.config.image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=list(self.config.mean), std=list(self.config.std)
                ),
            ]
        )

        self.cc = ChannelConcept()
        self.composite = EpsilonPlusFlat([SequentialMergeBatchNorm()])

        # no_param_grad=True to avoid attaching gradients to model params
        self.attribution = CondAttribution(self.model, no_param_grad=True)

        self.layer_names = get_layer_names(
            self.model, [torch.nn.Conv2d, torch.nn.Linear]
        )

        # Pick the last conv/linear layer if no default layer is specified
        if self.config.default_layer_name is None:
            if not self.layer_names:
                raise ValueError(
                    "No convolutional or linear layers found in model for CRP."
                )
            self.config.default_layer_name = self.layer_names[-1]

    # Public API - 2 functions ---
    def explain_image(
        self,
        image: Union[Image.Image, Tensor],
        target_class: Optional[int] = None,
        layer_name: Optional[str] = None,
        top_k: Optional[int] = None,
        return_heatmaps: bool = True,
    ) -> Dict[str, object]:

        target_class = (
            self.config.target_class if target_class is None else int(target_class)
        )
        layer_name = layer_name or self.config.default_layer_name
        top_k = top_k or self.config.top_k

        sample = self._prepare_input(image)
        conditions = [{"y": [target_class]}]

        attr = self.attribution(
            sample, conditions, self.composite, record_layer=self.layer_names
        )

        if layer_name not in attr.relevances:
            raise KeyError(
                f"Layer '{layer_name}' not found in CRP relevances. "
                f"Available keys: {list(attr.relevances.keys())}"
            )

        rel_layer = attr.relevances[layer_name] 
        rel_c = self.cc.attribute(rel_layer, abs_norm=True) 

        rel_values, concept_ids = torch.topk(rel_c[0], top_k)

        result: Dict[str, object] = {
            "concept_ids": concept_ids.detach().cpu(),  
            "relevances": rel_values.detach().cpu(),  
        }

        if return_heatmaps:
            heatmaps = self._compute_concept_heatmaps(
                sample,
                concept_ids=concept_ids,
                rel_values=rel_values,
                target_class=target_class,
                layer_name=layer_name,
            )
            result["heatmaps"] = heatmaps

        return result

    def save_concept_heatmaps(
        self,
        image: Union[Image.Image, Tensor],
        output_dir: PathLike,
        base_filename: str,
        target_class: Optional[int] = None,
        layer_name: Optional[str] = None,
        top_k: Optional[int] = None,
        cmap: str = "viridis",
    ) -> Dict[str, object]:

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        result = self.explain_image(
            image=image,
            target_class=target_class,
            layer_name=layer_name,
            top_k=top_k,
            return_heatmaps=True,
        )

        heatmaps: List[np.ndarray] = result["heatmaps"]  
        concept_ids: torch.Tensor = result["concept_ids"] 
        rel_values: torch.Tensor = result["relevances"]  

        saved_paths: List[Path] = []
        for cid, rel, hm in zip(concept_ids, rel_values, heatmaps):
            cid_int = int(cid.item())
            rel_percent = float(rel.item()) * 100.0

            fig, ax = plt.subplots(figsize=(6, 6))
            if hm.ndim == 2:
                im = ax.imshow(hm, cmap=cmap, vmin=0, vmax=1)
            else:
                # Assume (H, W, 3)
                im = ax.imshow(hm)
            ax.axis("off")
            plt.suptitle(
                f"Concept {cid_int}\nRelevance: {rel_percent:.2f}%",
                fontsize=14,
                color="black",
                fontweight="bold",
                y=0.95,
            )

            out_path = (
                output_dir
                / f"{base_filename}_heatmap_concept_{cid_int:03d}.png"
            )
            plt.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
            plt.close(fig)
            saved_paths.append(out_path)

        result["saved_paths"] = saved_paths
        return result


    # Internal helpers - 3 functions ---


    def _infer_device(self, model: nn.Module) -> torch.device:
        try:
            param = next(model.parameters())
            return param.device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _prepare_input(self, image: Union[Image.Image, Tensor]) -> Tensor:
        if isinstance(image, Image.Image):
            img = image.convert("RGB")
            tensor = self.transform(img).unsqueeze(0)  # [1, C, H, W]
        elif isinstance(image, torch.Tensor):
            tensor = image
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
        else:
            raise TypeError(
                f"Unsupported image type: {type(image)}. "
                "Expected PIL.Image.Image or torch.Tensor."
            )

        tensor = tensor.to(self.device)
        tensor.requires_grad = True
        return tensor

    def _compute_concept_heatmaps(
        self,
        sample: Tensor,
        concept_ids: torch.Tensor,
        rel_values: torch.Tensor,
        target_class: int,
        layer_name: str,
    ) -> List[np.ndarray]:

        heatmaps: List[np.ndarray] = []

        for cid, _rel in zip(concept_ids, rel_values):
            cid_int = int(cid.item())
            condition = [{layer_name: [cid_int], "y": [target_class]}]

            heatmap, _, _, _ = self.attribution(
                sample, condition, self.composite
            )
            heatmap_img = imgify(heatmap, symmetric=True, grid=(1, 1))

            if isinstance(heatmap_img, torch.Tensor):
                hm_np = heatmap_img.detach().cpu().numpy()
            else:
                hm_np = np.array(heatmap_img)

            while hm_np.ndim > 3 and hm_np.shape[0] == 1:
                hm_np = hm_np[0]

            heatmaps.append(hm_np)

        return heatmaps
