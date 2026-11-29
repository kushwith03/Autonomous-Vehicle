import sys
import os
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.transforms import build_train_transform, build_eval_transform


def test_train_transform_shape_and_normalization():
    img = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
    from PIL import Image
    pil_img = Image.fromarray(img)
    t = build_train_transform((128, 128))
    out = t(pil_img)
    assert out.shape == (3, 128, 128)
    assert out.dtype == torch.float32


def test_eval_transform_from_numpy():
    img = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
    t = build_eval_transform((128, 128), from_numpy=True)
    out = t(img)
    assert out.shape == (3, 128, 128)
    assert out.dtype == torch.float32
