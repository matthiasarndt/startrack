import math

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, pairwise_distances
from sklearn.utils import resample


def count_blob_neighbours(search_array, search_distance):
    bright_y, bright_x = np.where(search_array == 255)
    pixels = np.column_stack((bright_x, bright_y))
    neighbour_counts = np.empty(len(pixels), dtype=int)

    for i, (x, y) in enumerate(pixels):
        neighbours = (
            (np.abs(bright_x - x) < search_distance)
            & (np.abs(bright_y - y) < search_distance)
        )
        neighbour_counts[i] = np.count_nonzero(neighbours)

    return pixels, neighbour_counts


def identify_pixels_in_blobs(search_array, search_distance, minimum_pixels_for_blob):

    # Create an empty array to store pixels identified as being in clusters
    blob_mask = np.zeros(search_array.shape, dtype=np.uint8)
    pixels_in_blobs = []

    # Create star_pixels arrays
    bright_pixels_yx = np.array(np.where(search_array == 255))
    bright_pixels_y, bright_pixels_x = bright_pixels_yx

    # Check every point, and log which pixels exceed the search distance
    for i_pixel in range(bright_pixels_y.shape[0]):
        # Define the bounds to be searched
        ref_y, ref_x = bright_pixels_y[i_pixel], bright_pixels_x[i_pixel]
        lower_x = ref_x - search_distance
        upper_x = ref_x + search_distance
        lower_y = ref_y - search_distance
        upper_y = ref_y + search_distance

        # Check where mask overlaps and combine output into a single array
        mask_x = (bright_pixels_x > lower_x) & (bright_pixels_x < upper_x)
        mask_y = (bright_pixels_y > lower_y) & (bright_pixels_y < upper_y)
        mask_yx = mask_x & mask_y
        adjacent_pixels = np.vstack(
            (bright_pixels_y[mask_yx], bright_pixels_x[mask_yx])
        )

        # Add 1 because adjacent_pixels will always have a minimum length of 1 (as the reference pixel will be in it)
        if adjacent_pixels.shape[1] > (minimum_pixels_for_blob + 1):
            blob_mask[ref_y][ref_x] = 255
            pixels_in_blobs.append([ref_x, ref_y])

    return blob_mask, np.array(pixels_in_blobs)


def count_blobs_with_kmeans(
    pixels_in_blobs, max_n_blobs=100, max_n_pixels=2000, random_state=42
):

    if len(pixels_in_blobs) == 0:
        return 0, [], np.array([])

    upper_limit = min(len(pixels_in_blobs), max_n_blobs)
    if upper_limit <= 2:
        return 1, [1], np.array([1.0])

    blob_size_list = list(range(2, upper_limit))

    # Downsample fitting data if dataset is large
    if len(pixels_in_blobs) > max_n_pixels:
        fitting_array = resample(
            pixels_in_blobs, n_samples=max_n_pixels, random_state=random_state
        )
    else:
        fitting_array = pixels_in_blobs

    distances = pairwise_distances(fitting_array, metric="euclidean")

    silhouette_score_list = []
    for k in blob_size_list:
        kmeans = MiniBatchKMeans(n_clusters=k, random_state=random_state)
        labels = kmeans.fit_predict(fitting_array)
        score = silhouette_score(distances, labels, metric="precomputed")
        silhouette_score_list.append(score)

    silhouette_scores = np.array(silhouette_score_list)
    n_blobs = np.array(blob_size_list)[np.argmax(silhouette_scores)]

    return n_blobs, blob_size_list, silhouette_score_list


def count_blobs_with_flood_fill(search_array):

    search_array = search_array.copy()
    visited_array = np.zeros_like(search_array, dtype=bool)
    height, width = search_array.shape
    n_blobs = 0

    for x_pixel in range(height):
        for y_pixel in range(width):
            if (
                search_array[x_pixel, y_pixel] == 255
                and not visited_array[x_pixel, y_pixel]
            ):
                visited_array = _flood_fill(
                    search_array, visited_array, x_pixel, y_pixel, height, width
                )
                n_blobs += 1

    return n_blobs


def _flood_fill(search_array, visited_array, x_start, y_start, height, width):
    """Private helper method for flood fill blob detection."""
    search_coords = [(x_start, y_start)]

    while search_coords:
        x_search, y_search = search_coords.pop()

        is_within_bounds = (0 <= x_search < height) and (0 <= y_search < width)

        if is_within_bounds:
            is_bright_pixel = search_array[x_search, y_search] == 255
            is_not_visited = not visited_array[x_search, y_search]

            if is_bright_pixel and is_not_visited:
                visited_array[x_search, y_search] = True

                search_coords.extend(
                    [
                        (x_search - 1, y_search),
                        (x_search + 1, y_search),
                        (x_search, y_search - 1),
                        (x_search, y_search + 1),
                    ]
                )

    return visited_array


def assess_blob_symmetry(search_array):

    symmetry_score = 1

    return symmetry_score


def isolate_largest_blob_in_cluster_of_blobs(
    input_array, detection_rad_guess, iteration_multiplier=1.05
):

    # detection_rad_guess: the initial guess for star detection radius
    # math.pi*r_iteration**2: min_star_num is updated, with the assumption that ALL pixels equivalent to the area of the MUST be filled!

    # Define the initial properties of the solver:
    r_iteration = detection_rad_guess
    iterate = True

    # Perform the first calculation
    filtered_space, _ = identify_pixels_in_blobs(
        search_array=input_array,
        search_distance=r_iteration,
        minimum_pixels_for_blob=(math.pi * r_iteration**2),
    )
    n_spots_iteration = count_blobs_with_flood_fill(filtered_space)

    # Continue to calculate values until the residual drops to 0
    while iterate:
        # Two exit conditions:
        # 1) if n_spots_iteration is reduced to 0, it means that both stars were likely very similar in size, implying a large number of small stars
        #    was falsely identified as a single large stars
        # 2) if n_spots is reduced to 1, it means that a single large star has been successfully identified!
        if n_spots_iteration <= 1:
            iterate = False

        r_iteration = r_iteration * iteration_multiplier

        filtered_space, _ = identify_pixels_in_blobs(
            search_array=input_array,
            search_distance=r_iteration,
            minimum_pixels_for_blob=(math.pi * r_iteration**2),
        )
        n_spots_iteration = count_blobs_with_flood_fill(filtered_space)

    return filtered_space


def create_blob_bounding_box(coords, perimeter_expansion):

    x_max = int(coords[:, 0].max() + perimeter_expansion)
    x_min = int(coords[:, 0].min() - perimeter_expansion)
    y_max = int(coords[:, 1].max() + perimeter_expansion)
    y_min = int(coords[:, 1].min() - perimeter_expansion)

    return x_max, x_min, y_max, y_min


def compute_blob_centroid_and_intensity(blob_mask):
    """Computes intensity sum and intensity-weighted centroid coordinates for a 2D array."""

    intensity = int(np.sum(blob_mask))

    if intensity == 0:
        return [np.nan, np.nan], np.nan

    try:
        y_indices, x_indices = np.indices(blob_mask.shape)
        x_centroid = np.sum(x_indices * blob_mask) / intensity
        y_centroid = np.sum(y_indices * blob_mask) / intensity
        return [float(x_centroid), float(y_centroid)], intensity

    except (ValueError, ZeroDivisionError):
        return [np.nan, np.nan], np.nan
