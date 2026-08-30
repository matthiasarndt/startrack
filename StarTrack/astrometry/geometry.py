import numpy as np

def compute_vectors_from_largest_star(centroid_list, magnitude_list):

    i_ref_star = np.argmax(magnitude_list)
    ref_magnitudes, ref_angles = compute_vectors_from_index_star(i_ref_star, centroid_list)

    return ref_magnitudes, ref_angles

def compute_vectors_from_index_star(i_ref_star, centroid_list):

    ref_star = centroid_list[i_ref_star, :]

    non_ref_stars = np.copy(centroid_list)
    non_ref_stars = np.delete(non_ref_stars, i_ref_star, axis=0)
    delta = non_ref_stars - ref_star

    ref_magnitudes = np.linalg.norm(delta, axis=1)
    ref_angles = np.arctan2(delta[:, 1], delta[:, 0])

    return ref_magnitudes, ref_angles

