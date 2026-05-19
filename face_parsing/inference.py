from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

from models.bisenet import BiSeNet
from utils.common import vis_parsing_maps

from .paths import default_assets_images_dir, default_assets_results_dir, default_weights_dir

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)


def prepare_image(image: Image.Image, input_size: Tuple[int, int] = (512, 512)) -> torch.Tensor:
    """Resize + normalize a PIL image and return a tensor of shape (1,3,H,W)."""
    resized_image = image.resize(input_size, resample=Image.BILINEAR)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    image_tensor = transform(resized_image)
    return image_tensor.unsqueeze(0)


def load_model(model_name: str, num_classes: int, weight_path: str | os.PathLike[str], device: torch.device) -> torch.nn.Module:
    model = BiSeNet(num_classes, backbone_name=model_name)
    model.to(device)

    weight_path = str(weight_path)
    if os.path.exists(weight_path):
        model.load_state_dict(torch.load(weight_path, map_location=device))
    else:
        raise ValueError(f'Weights not found from given path ({weight_path})')

    model.eval()
    return model


def get_files_to_process(input_path: str | os.PathLike[str]) -> List[str]:
    input_path = str(input_path)

    if os.path.isfile(input_path):
        return [input_path]

    files = [os.path.join(input_path, f) for f in os.listdir(input_path)]
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    return [f for f in files if os.path.isfile(f) and f.lower().endswith(image_extensions)]


@torch.no_grad()
def inference(params: argparse.Namespace) -> None:
    output_path = Path(params.output) / params.model
    output_path.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    num_classes = 19

    model = load_model(params.model, num_classes, params.weight, device)
    logger.info(f'Model loaded successfully: {params.model}')

    files_to_process = get_files_to_process(params.input)
    logger.info(f'Found {len(files_to_process)} files to process')

    for file_path in tqdm(files_to_process, desc='Processing images'):
        filename = os.path.basename(file_path)
        root_ext_pair = os.path.splitext(filename)
        save_raw_path = output_path / (root_ext_pair[0] + '_raw.png')
        save_path = output_path / filename

        try:
            image = Image.open(file_path).convert('RGB')
            original_size = image.size  # (width, height)

            image_batch = prepare_image(image).to(device)

            output = model(image_batch)[0]
            predicted_mask = output.squeeze(0).cpu().numpy().argmax(0)

            mask_pil = Image.fromarray(predicted_mask.astype(np.uint8))
            restored_mask = mask_pil.resize(original_size, resample=Image.NEAREST)

            mask_pil = restored_mask
            mask_pil.save(save_raw_path)

            predicted_mask = np.array(mask_pil)

            vis_parsing_maps(
                image,
                predicted_mask,
                save_image=True,
                save_path=str(save_path),
            )

        except Exception as e:
            logger.error(f'Error processing {file_path}: {e}')
            continue

    logger.info(f'Processing complete. Results saved to {output_path}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Face parsing inference')
    parser.add_argument('--model', type=str, default='resnet18', choices=['resnet18', 'resnet34'], help='model backbone')
    parser.add_argument(
        '--weight',
        type=str,
        default=str(default_weights_dir() / 'resnet18.pt'),
        help='path to trained model, e.g. weights/resnet18.pt',
    )
    parser.add_argument('--input', type=str, default=str(default_assets_images_dir()), help='path to image or folder of images')
    parser.add_argument('--output', type=str, default=str(default_assets_results_dir()), help='path to save results')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inference(params=args)


if __name__ == '__main__':
    main()

