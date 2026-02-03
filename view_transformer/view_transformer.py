import numpy as np
import cv2
from utils.bbox_utils import get_center_of_bbox  # import your utility

class ViewTransformer:
    def __init__(self):
        court_width = 68
        court_length = 23.32

        self.pixel_vertices = np.array([
            [110, 1035],
            [265, 275],
            [910, 260],
            [1640, 965]
        ], dtype=np.float32)

        self.target_vertices = np.array([
            [0, court_width],
            [0, 0],
            [court_length, 0],
            [court_length, court_width]
        ], dtype=np.float32)

        self.perspective_transformer = cv2.getPerspectiveTransform(self.pixel_vertices, self.target_vertices)

    def transform_point(self, point):
        point = np.array([[point]], dtype=np.float32)  # shape (1,1,2)
        transformed_point = cv2.perspectiveTransform(point, self.perspective_transformer)
        return transformed_point[0][0]

    def add_transformed_position_to_tracks(self, tracks):
        for object_type, object_tracks in tracks.items():
            for frame_num, frame_tracks in enumerate(object_tracks):
                for track_id, track_info in frame_tracks.items():
                    # ✅ FIX : Get position from bbox (not position_adjusted)
                    if "bbox" not in track_info:
                        continue

                    bbox = track_info["bbox"]
                    center = get_center_of_bbox(bbox)  # (x,y) center of bbox

                    transformed_position = self.transform_point(center)
                    transformed_position = transformed_position.tolist()

                    # save it safely
                    track_info["position_transformed"] = transformed_position

