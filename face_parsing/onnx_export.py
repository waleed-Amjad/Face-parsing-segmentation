from __future__ import annotations

import argparse

import torch

from models.bisenet import BiSeNet

from .paths import default_weights_dir


def torch2onnx_export(params: argparse.Namespace) -> None:
    num_classes = 19

    model = BiSeNet(num_classes, backbone_name=params.model)
    model.load_state_dict(torch.load(params.weight, map_location='cpu'))
    model.eval()

    onnx_model_path = params.weight.replace('.pt', '.onnx')

    dummy_input = torch.randn(1, 3, 512, 512, requires_grad=True)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_model_path,
        export_params=True,
        opset_version=20,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'},
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Face parsing inference')
    parser.add_argument('--model', type=str, default='resnet18', help='model name, i.e resnet18, resnet34')
    parser.add_argument(
        '--weight',
        type=str,
        default=str(default_weights_dir() / 'resnet18.pt'),
        help='path to trained model, e.g. weights/resnet18.pt',
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    torch2onnx_export(params=args)

