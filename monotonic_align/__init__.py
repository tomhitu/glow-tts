# import numpy as np
# import torch
# from .monotonic_align.core import maximum_path_c
#
#
# def maximum_path(value, mask):
#   """ Cython optimised version.
#   value: [b, t_x, t_y]
#   mask: [b, t_x, t_y]
#   """
#   value = value * mask
#   device = value.device
#   dtype = value.dtype
#   value = value.data.cpu().numpy().astype(np.float32)
#   path = np.zeros_like(value).astype(np.int32)
#   mask = mask.data.cpu().numpy()
#
#   t_x_max = mask.sum(1)[:, 0].astype(np.int32)
#   t_y_max = mask.sum(2)[:, 0].astype(np.int32)
#   maximum_path_c(path, value, t_x_max, t_y_max)
#   return torch.from_numpy(path).to(device=device, dtype=dtype)

import torch
import numpy as np


def maximum_path(value, mask):
    """
    Pure PyTorch implementation to replace Cython version.
    value: [b, t_x, t_y]
    mask: [b, t_x, t_y]
    """
    value = value * mask
    device = value.device
    dtype = value.dtype

    b, t_x, t_y = value.shape
    path = torch.zeros_like(value, dtype=torch.float32)

    for batch in range(b):
        v = value[batch]  # [t_x, t_y]
        m = mask[batch]
        dp = torch.full_like(v, float("-inf"))
        dp[0, 0] = v[0, 0]

        # forward DP
        for i in range(t_x):
            for j in range(t_y):
                if not m[i, j]:
                    continue
                if i > 0:
                    dp[i, j] = max(dp[i, j], dp[i - 1, j] + v[i, j])
                if j > 0:
                    dp[i, j] = max(dp[i, j], dp[i, j - 1] + v[i, j])

        # backtrack
        i, j = t_x - 1, t_y - 1
        while i >= 0 and j >= 0:
            path[batch, i, j] = 1.0
            if i == 0 and j == 0:
                break
            if i > 0 and dp[i, j] == dp[i - 1, j] + v[i, j]:
                i -= 1
            elif j > 0 and dp[i, j] == dp[i, j - 1] + v[i, j]:
                j -= 1
            else:
                i -= 1  # fallback if match fails (shouldn't happen if numerical stability is good)

    return path.to(device=device, dtype=dtype)
