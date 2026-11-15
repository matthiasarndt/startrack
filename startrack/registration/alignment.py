
import numpy as np

from skimage.transform import estimate_transform, warp

from startrack.frames.light_frame import LightFrame
from startrack.registration.vector_matching import assess_if_vectors_match


def compute_target_alignment_vectors(ref_frame: LightFrame, target_frame: LightFrame):

    ranked_indices = np.argsort(target_frame.magnitude_list)[::-1]

    for idx_star in ranked_indices:
        candidate_target_geometry = target_frame.compute_geometry_from_index_star(idx_star)

        try:
            target_alignment_vectors = assess_if_vectors_match(
                ref_geometry=ref_frame.geometry,
                candidate_target_geometry=candidate_target_geometry,
                ref_centroids=ref_frame.centroid_list,
                target_centroids=target_frame.centroid_list,
                idx_candidate_anchor=idx_star,
            )
            return target_alignment_vectors, candidate_target_geometry

        except (IndexError, ValueError):
            continue

    return None

def compute_ref_alignment_vectors(frame: LightFrame):

    idx_anchor = frame.geometry['i_ref_star']

    # Extract anchor centroid and remaining centroids cleanly
    anchor_coord = frame.centroid_list[idx_anchor: idx_anchor + 1]
    other_coords = np.delete(frame.centroid_list, idx_anchor, axis=0)

    # Combine centroids and angles (anchor star gets angle 0.0)
    coords = np.vstack([other_coords, anchor_coord])
    angles = np.append(frame.geometry['ref_angles'], 0.0)

    # Sort descending by angle
    sort_indices = np.argsort(angles)[::-1]

    alignment_vectors = {
        'coords': coords[sort_indices],
        'angles': angles[sort_indices],
    }

    return alignment_vectors

def align_target_frame_to_reference(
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