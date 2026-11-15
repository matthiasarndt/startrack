import numpy as np

def compute_vectors_from_index_star(i_ref_star: int, centroid_list: list) -> dict:
    ref_star = centroid_list[i_ref_star]

    # np.delete creates a copy automatically, so np.copy is not needed
    non_ref_stars = np.delete(centroid_list, i_ref_star, axis=0)
    delta = non_ref_stars - ref_star

    return {
        "i_ref_star": i_ref_star,
        "ref_magnitudes": np.linalg.norm(delta, axis=1),
        "ref_angles": np.arctan2(delta[:, 1], delta[:, 0]),
        "ref_star": ref_star,
        "non_ref_stars": non_ref_stars,
    }