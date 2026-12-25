import numpy as np

from startrack.alignment.vector_matching import assess_if_vectors_match
from startrack.alignment.warp import warp_frame_with_coords
from startrack.frame.frame import Frame


class TargetFrame(Frame):
    def compute_alignment_vectors(self, ref_frame):
        ranked_indices = np.argsort(self.magnitude_list)[::-1]

        for idx_star in ranked_indices:
            candidate_geometry = self.compute_geometry(idx_star)

            try:
                target_vectors = assess_if_vectors_match(
                    ref_geometry=ref_frame.geometry,
                    candidate_target_geometry=candidate_geometry,
                    ref_centroids=ref_frame.centroid_list,
                    target_centroids=self.centroid_list,
                    idx_candidate_anchor=idx_star,
                )
            except (IndexError, ValueError):
                continue

            self._assign_alignment_vectors(target_vectors)
            return self

        raise ValueError("Could not match target stars to reference frame.")

    def align(self, target_data: np.ndarray, ref_alignment_vectors: dict) -> np.ndarray:
        if not hasattr(self, "alignment_vectors"):
            raise RuntimeError("Compute alignment vectors before alignment.")

        return warp_frame_with_coords(
            target_data=target_data,
            target_align_coords=self.alignment_vectors["coords"],
            ref_align_coords=ref_alignment_vectors["coords"],
        )
