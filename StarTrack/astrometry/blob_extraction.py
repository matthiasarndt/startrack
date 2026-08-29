import numpy as np

def identify_pixels_in_blobs(search_array, search_distance, minimum_pixels_for_blob):

    # Create empty array to store pixels identified as being in clusters
    blob_mask = np.zeros(search_array.shape, dtype=np.uint8)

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

    return blob_mask

def assess_blob_symmetry(search_array):

    symmetry_score = 1

    return symmetry_score