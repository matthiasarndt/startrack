import numpy as np


def assess_if_vectors_match(ref_geometry: dict, candidate_target_geometry: dict, ref_centroids: np.ndarray, target_centroids: np.ndarray, idx_candidate_anchor: int) -> dict:

    # The reference frame will always have fewer identified alignment stars than the target reference frames (e.g. 5 vs 10).
    # The job of this method is to run through each of the 5 reference alignment stars, and work out which of the 10 stars in the target frame are identical to those 5 stars.
    # TODO: Re-factor this and _match_target_vector_to_ref_vector to be vectorised

    # Calculate how many alignment stars are required and create empty output lists
    n_alignment_stars = len(ref_centroids)
    target_coords = []
    target_angles = []

    # Filter star co-ordinates and store properties of identified aligning stars in the reference frame:
    # Run through stars up until n_alignment - 1, because the reference alignment star is already known, and the rest need to be processed
    for idx_ref_alignment_star in range(n_alignment_stars - 1):
        matched_coord, matched_angle = _match_target_vector_to_ref_vector(
            ref_geometry=ref_geometry,
            target_geometry=candidate_target_geometry,
            target_centroids=target_centroids,
            idx_ref_star=idx_ref_alignment_star,
        )
        target_coords.append(matched_coord)
        target_angles.append(matched_angle)

    # Add reference star details
    target_coords.append(
        target_centroids[idx_candidate_anchor]
    )
    target_angles.append(0)

    # Convert to numpy arrays and sort descending by angle relative to reference star
    coords = np.array(target_coords)
    angles = np.array(target_angles)

    sort_indices = np.argsort(angles)[::-1]

    return {
        'coords': coords[sort_indices],
        'angles': angles[sort_indices],
    }

def _match_target_vector_to_ref_vector(ref_geometry: dict, target_geometry: dict, target_centroids: np.ndarray, idx_ref_star: int, angle_tol: float | int = 0.01, radius_scale: int = 1000):

    # TODO: Refactor this to make it more robust in future, add additional fallbacks and checks

    radius_tol = radius_scale * angle_tol

    # Determine tolerance for determining the aligning stars
    filter_angle = ref_geometry['ref_angles'][idx_ref_star]
    stars_in_angle_tol = np.where(
        np.abs(target_geometry['ref_angles'] - filter_angle) < angle_tol
    )[0]

    if len(stars_in_angle_tol) == 1:
        idx_identified_alignment_star_angle = stars_in_angle_tol[0]
    else:
        # Multiple stars are within the search angle. to isolate the correct alignment star, a further search is done on radius:
        # Tolerance scaled to account for order of magnitude difference between radiance and pixel distance
        filter_distance = ref_geometry['ref_magnitudes'][idx_ref_star]
        stars_in_radius_tol = np.where(
            np.abs(target_geometry['ref_magnitudes'] - filter_distance)
            < radius_tol
        )[0]
        idx_identified_alignment_star_angle = np.intersect1d(stars_in_angle_tol, stars_in_radius_tol)[0]

    # Co-ordinates of non-reference stars flagged by the indices above are extracted:
    # The indices in the main array of star centroids is found here, based on the exact star co-ordinates provided above
    non_ref_stars = target_geometry['non_ref_stars'][idx_identified_alignment_star_angle, :]
    idx_identified_alignment_star_centroid = np.where(
        np.all(target_centroids == non_ref_stars, axis=1)
    )[0][0]

    # Extract the exact co-ordinate and angle of this alignment star
    coord = target_centroids[idx_identified_alignment_star_centroid]
    angle = target_geometry['ref_angles'][idx_identified_alignment_star_angle]

    return coord, angle
