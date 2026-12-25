
import numpy as np

from skimage.transform import estimate_transform, warp

def warp_frame_with_coords(
        target_data: np.ndarray,
        target_align_coords: np.ndarray,
        ref_align_coords: np.ndarray
) -> np.ndarray:

    input_dtype = target_data.dtype
    spatial_shape = target_data.shape[1:]

    alignment_transform = estimate_transform(
        "affine", target_align_coords, ref_align_coords
    )

    warped_channels = []
    for i in range(target_data.shape[0]):
        warped_channel = warp(
            image=target_data[i],
            inverse_map=alignment_transform.inverse,
            output_shape=spatial_shape,
            preserve_range=True,
        )
        warped_channels.append(warped_channel)

    warped_data = np.stack(warped_channels, axis=0)

    return warped_data.astype(input_dtype)