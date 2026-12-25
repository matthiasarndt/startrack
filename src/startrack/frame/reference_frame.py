import numpy as np

from startrack.frame.frame import Frame


class ReferenceFrame(Frame):
    def compute_alignment_vectors(self):
        if self.magnitude_list.size == 0:
            raise ValueError("Cannot compute geometry: no stars were detected in the frame.")

        self.geometry = self.compute_geometry(np.argmax(self.magnitude_list))
        idx_anchor = self.geometry["i_ref_star"]
        anchor_coord = self.centroid_list[idx_anchor:idx_anchor + 1]
        other_coords = np.delete(self.centroid_list, idx_anchor, axis=0)

        coords = np.vstack([other_coords, anchor_coord])
        angles = np.append(self.geometry["ref_angles"], 0.0)
        sort_indices = np.argsort(angles)[::-1]

        self._assign_alignment_vectors({
            "coords": coords[sort_indices],
            "angles": angles[sort_indices],
        })
        return self
