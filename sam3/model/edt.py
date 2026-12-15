# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import numpy as np
import torch


def edt_triton(data: torch.Tensor):
    from sam3.perflib.triton.edt import edt_triton as cuda_edt

    return cuda_edt(data)


def euclidean_distance_transform(data: torch.Tensor):
    """Return float32 distances for a batch of binary images on its input device."""
    assert data.ndim == 3
    if data.is_cuda:
        return edt_triton(data)
    if data.numel() == 0:
        return torch.empty_like(data, dtype=torch.float32)

    import cv2

    images = data.cpu().ne(0).to(torch.uint8).contiguous().numpy()
    distances = np.empty(images.shape, dtype=np.float32)
    for index, image in enumerate(images):
        if image.all():
            # The CUDA transform initializes pixels without background to sqrt(1e18).
            distances[index].fill(1e9)
        else:
            distances[index] = cv2.distanceTransform(
                image, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
    return torch.from_numpy(distances).to(data.device)
