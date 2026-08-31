import math
import numpy as np
from scipy.ndimage import gaussian_filter
from matplotlib import pyplot as plt
from StarTrack.astrometry.blob_extraction import create_blob_bounding_box, count_blobs_with_flood_fill, \
    calculate_blob_centroid_and_intensity, isolate_largest_blob


def _compute_star_metrics(mono_array, star_pixels_xy, detection_threshold):

    # Create a box bounding the star
    max_x, min_x, max_y, min_y = create_blob_bounding_box(coords=star_pixels_xy, perimeter_expansion=2)
    bounded_star = mono_array[min_y:max_y, min_x:max_x]

    # Pre-process the star to remove high frequency noise, then find the number of connected features
    threshold = detection_threshold - 20 # Lower threshold used to fully capture star features
    bounded_star_threshold = _preprocess_star_mask(bounded_star=bounded_star, threshold=threshold)
    n_spots = count_blobs_with_flood_fill(search_array=bounded_star_threshold)

    # Create an empty mask of the star field
    starfield_mask = np.zeros_like(mono_array)

    # Treat 0 or >= 6 spots as false detections/noise
    if not (1 <= n_spots <= 5):
        return [np.nan, np.nan], np.nan

    if n_spots == 1:
        # Retain original intensities where above threshold
        bounded_star_filtered = np.where(bounded_star >= threshold, bounded_star, 0)

    else:  # n_spots is between 2 and 5
        # Count bright pixels using np.count_nonzero
        n_bright_pixels = np.count_nonzero(bounded_star_threshold == 255)
        mean_bright_spot_area = n_bright_pixels / n_spots
        mean_bright_spot_radius = math.sqrt(mean_bright_spot_area / math.pi)

        bounded_star_filtered = isolate_largest_blob(
            input_array=bounded_star_threshold,
            detection_rad_guess=mean_bright_spot_radius,
        )

    # Assign filtered box into the full starfield mask
    starfield_mask[min_y:max_y, min_x:max_x] = bounded_star_filtered

    star_centroid, star_intensity = calculate_blob_centroid_and_intensity(
        blob_mask=starfield_mask
    )

    return star_centroid, star_intensity

def _preprocess_star_mask(bounded_star, threshold, blur_r=2, intensity_cutoff=100):
    """
    Blurs the original image and thresholds against continuous intensity values.
    Returns a binary mask array with values 0 or 255.
    NOTE: I am unsure if the changes to this method are better! May be worth rolling back in the future.
    """
    # 1. Blur the raw intensity crop directly
    blurred = gaussian_filter(bounded_star.astype(np.float32), sigma=blur_r)

    # 2. Combine the detection threshold and intensity cutoff
    effective_cutoff = max(threshold, intensity_cutoff)

    # 3. Create uint8 mask (0 or 255)
    return ((blurred > effective_cutoff) * 255).astype(np.uint8)

def _plot_detected_stars(mono_array, centroid_list, magnitude_list):
    """
    Plots a monochromatic image overlaying red circles around detected star centroids.
    """
    n_clusters = len(centroid_list)

    plt.figure(figsize=(16, 12))
    plt.imshow(mono_array, cmap="gray")

    for i in range(n_clusters):
        x, y = centroid_list[i]
        marker_r = math.sqrt(magnitude_list[i] / math.pi)
        plt.scatter(x, y, facecolors="none", edgecolors="red", s=(marker_r + 50))

    plt.title(f"Largest {n_clusters} stars detected inside search area")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.gca().invert_yaxis()
    plt.grid(False)
    plt.show()