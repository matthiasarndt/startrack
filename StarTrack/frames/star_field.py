import numpy as np
from StarTrack.astrometry.blob_extraction import identify_pixels_in_blobs, count_blobs_with_kmeans
from StarTrack.astrometry.star_detection import _compute_star_metrics, _plot_detected_stars
from sklearn.cluster import KMeans, MiniBatchKMeans

class Starfield:
    def __init__(self, state):
        self.state = state
        self.inputs = self.state.inputs

    def count_detected_stars(self, *args):

        _,self.state.pixels_in_clusters = identify_pixels_in_blobs(search_array=self.state.threshold_array, search_distance=self.inputs.star_detect_radius, minimum_pixels_for_blob=self.inputs.star_detect_pixels)

        self.state.n_clusters,_,_ =  count_blobs_with_kmeans(pixels_in_blobs=self.state.pixels_in_clusters)

        return self

    def characterise_detected_stars(self, *args):

        # k means, labels for correct number of clusters
        kmeans = KMeans(n_clusters=self.state.n_clusters, random_state=42)
        labels = kmeans.fit_predict(self.state.pixels_in_clusters)

        # create empty output arrays for centroids and intensities
        centroid_list = np.empty((self.state.n_clusters, 2))
        intensity_list = np.empty(self.state.n_clusters)

        #  catalogue properties for each star - note that this will be unsorted!
        for i_star in range(0, self.state.n_clusters):
            i_label = np.where(labels == i_star)
            star_pixels_xy = self.state.pixels_in_clusters[i_label]
            centroid, intensity = _compute_star_metrics(mono_array=self.state.mono_array, star_pixels_xy=star_pixels_xy, detection_threshold=self.inputs.threshold)
            centroid_list[i_star, :] = centroid
            intensity_list[i_star] = intensity

        # remove all NaNs, thereby returning lists which represent the true number of identified stars
        centroid_list = centroid_list[~np.isnan(centroid_list).any(axis=1)]
        intensity_list = intensity_list[~np.isnan(intensity_list)]

        # update the number of clusters to the number of actual positively identified stars
        self.state.centroid_list = centroid_list
        self.state.magnitude_list = intensity_list # currently bincount is used as it is more robust than the intensity value calculated above

        # plot identified stars
        if self.inputs.verbosity > 0:
            _plot_detected_stars(mono_array=self.state.mono_array, centroid_list=centroid_list, magnitude_list=intensity_list)

        return self