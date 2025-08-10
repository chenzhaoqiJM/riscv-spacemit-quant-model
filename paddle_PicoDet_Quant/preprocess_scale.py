from typing import Any, Union, Dict, Sequence
import torch
import cv2
import numpy as np



def preprocess_image_scale(path_list: Sequence[str], input_parametr: dict) -> torch.Tensor:
    # 加载图像
    batch_list = []

    for file_path in path_list:
        image = cv2.imread(file_path)
        
        origin_shape = image.shape[:2]
        im_scale_y = float(320) / float(origin_shape[0])
        im_scale_x = float(320) / float(origin_shape[1])
        scale_factor = np.array([[im_scale_y, im_scale_x]]).astype('float32')

        scale_factor_ = torch.from_numpy(scale_factor)
        # scale_factor_ = torch.unsqueeze(scale_factor_, 0)
        batch_list.append(scale_factor_)
    return torch.cat(batch_list, dim=0)
