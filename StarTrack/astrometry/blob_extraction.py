import numpy as np

def identify_pixels_in_blobs(search_array, search_distance, minimum_pixels_for_blob):

    # Create empty array to store pixels identified as being in clusters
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
        adjacent_pixels = np.vstack((bright_pixels_y[mask_yx], bright_pixels_x[mask_yx]))

        # Add 1 because adjacent_pixels will always have a minimum length of 1 (as the reference pixel will be in it)
        if adjacent_pixels.shape[1] > (minimum_pixels_for_blob + 1):
            blob_mask[ref_y][ref_x] = 255
            pixels_in_blobs.append([ref_x, ref_y])

    return blob_mask, np.array(pixels_in_blobs)

def assess_blob_symmetry(search_array):

    symmetry_score = 1

    return symmetry_score

def count_blobs_with_flood_fill(search_array):
    search_array = search_array.copy()
    visited_array = np.zeros_like(search_array, dtype=bool)
    height, width = search_array.shape
    count = 0

    for x_pixel in range(height):
        for y_pixel in range(width):
            if search_array[x_pixel, y_pixel] == 255 and not visited_array[x_pixel, y_pixel]:
                visited_array = _flood_fill(search_array, visited_array, x_pixel, y_pixel, height, width)
                count += 1

    return count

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

                search_coords.extend([
                    (x_search - 1, y_search),
                    (x_search + 1, y_search),
                    (x_search, y_search - 1),
                    (x_search, y_search + 1)
                ])

    return visited_array
