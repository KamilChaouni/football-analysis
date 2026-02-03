import sys
sys.path.append("../")
import cv2
from utils.bbox_utils import measure_distance, get_center_of_bbox, get_bbox_width

def get_foot_position(bbox):
    x1, y1, x2, y2 = bbox
    foot_x = (x1 + x2) / 2
    foot_y = y2
    return (foot_x, foot_y)




class SpeedAndDistanceEstimator:
    def __init__(self):
        self.frame_window = 5
        self.frame_rate = 24

    def add_speed_and_distance_to_tracks(self, tracks):
        total_distance = {}

        for object_type, object_tracks in tracks.items():
            if object_type in {"ball", "referee"}:
                continue

            number_of_frames = len(object_tracks)
            for frame_num in range(0, number_of_frames, self.frame_window):
                last_frame = min(frame_num + self.frame_window, number_of_frames - 1)

                for track_id, _ in object_tracks[frame_num].items():
                    if track_id not in object_tracks[last_frame]:
                        continue

                    start_position = object_tracks[frame_num][track_id].get("position_transformed")
                    end_position = object_tracks[last_frame][track_id].get("position_transformed")

                    if start_position is None or end_position is None:
                        continue

                    distance_covered = measure_distance(start_position, end_position)
                    time_elapsed = (last_frame - frame_num) / self.frame_rate
                    if time_elapsed == 0:
                        continue  # avoid division by zero

                    speed_m_per_s = distance_covered / time_elapsed
                    speed_km_per_h = speed_m_per_s * 3.6

                    if object_type not in total_distance:
                        total_distance[object_type] = {}
                    if track_id not in total_distance[object_type]:
                        total_distance[object_type][track_id] = 0

                    total_distance[object_type][track_id] += distance_covered

                    for frame_batch_num in range(frame_num, last_frame + 1):
                        if track_id not in tracks[object_type][frame_batch_num]:
                            continue
                        tracks[object_type][frame_batch_num][track_id]["speed"] = speed_km_per_h
                        tracks[object_type][frame_batch_num][track_id]["distance"] = total_distance[object_type][track_id]

    def draw_speed_and_distance(self, frames, tracks):
        output_frames = []

        for frame_num, frame in enumerate(frames):
            for object_type, object_tracks in tracks.items():
                if object_type in {"ball", "referee"}:
                    continue

                if frame_num >= len(object_tracks):
                    continue

                for track_info in object_tracks[frame_num].values():
                    speed = track_info.get('speed')
                    distance = track_info.get('distance')
                    if speed is None or distance is None:
                        continue

                    bbox = track_info['bbox']
                    position = list(get_foot_position(bbox))
                    position[1] += 40  # move label slightly below the foot
                    position = tuple(map(int, position))

                    cv2.putText(frame, f"Speed: {speed:.2f} km/h", position, cv2.FONT_HERSHEY_SIMPLEX, 
                                0.5, (0, 0, 0), 2)
                    cv2.putText(frame, f"Distance: {distance:.2f} m", (position[0], position[1] + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

            output_frames.append(frame)

        return output_frames