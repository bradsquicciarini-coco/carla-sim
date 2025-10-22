import math

import numpy as np
from numpy.typing import NDArray


class RegulatedPurePursuit:
    def __init__(
        self,
        lookahead_base=1.0,
        lookahead_gain=0.1,
        max_lookahead=2.0,
        wheelbase=0.5,
        max_steering_angle_degrees=20,
    ):
        self.lookahead_base = lookahead_base
        self.lookahead_gain = lookahead_gain
        self.max_lookahead = max_lookahead
        self.wheelbase = wheelbase
        self.max_steering_angle = math.radians(max_steering_angle_degrees)

    def compute_lookahead_distance(self, speed: float) -> float:
        return min(self.lookahead_base + self.lookahead_gain * speed, self.max_lookahead)

    def find_target_point(self, path: NDArray, position: NDArray, lookahead_distance: float) -> NDArray:
        closest_point = None
        closest_dist = float("inf")
        target_point = None

        for i in range(len(path) - 1):
            start = path[i]
            end = path[i + 1]
            segment_vector = end - start
            start_to_position = position - start

            t = np.dot(start_to_position, segment_vector) / np.dot(segment_vector, segment_vector)
            t = np.clip(t, 0, 1)
            projection = start + t * segment_vector

            dist_to_position = np.linalg.norm(projection - position)

            if dist_to_position < closest_dist:
                closest_dist = dist_to_position
                closest_point = projection

            if closest_dist >= lookahead_distance:
                break

        if closest_point is not None:
            for i in range(len(path) - 1):
                start = path[i]
                end = path[i + 1]
                segment_vector = end - start

                t = np.dot(closest_point - start, segment_vector) / np.dot(segment_vector, segment_vector)
                t = np.clip(t, 0, 1)
                interpolated_point = start + t * segment_vector

                dist_to_position = np.linalg.norm(interpolated_point - position)

                if dist_to_position >= lookahead_distance:
                    alpha = lookahead_distance / dist_to_position
                    target_point = (1 - alpha) * closest_point + alpha * interpolated_point
                    break

        return target_point if target_point is not None else path[-1]

    def compute_steering_angle(self, target_point: NDArray, position: NDArray, heading: float) -> float:
        dx = target_point[0] - position[0]
        dy = target_point[1] - position[1]

        target_angle = np.arctan2(dy, dx)
        angle_diff = target_angle - heading
        distance_to_target = np.linalg.norm([dx, dy])
        raw_steering_angle = np.arctan2(2 * self.wheelbase * np.sin(angle_diff), distance_to_target)
        steering_angle = max(min(raw_steering_angle, self.max_steering_angle), -1 * self.max_steering_angle)

        return steering_angle

    def control(self, path: NDArray, position: NDArray, heading: float, speed: float):
        lookahead_distance = self.compute_lookahead_distance(speed)
        target_point = self.find_target_point(path, position, lookahead_distance)
        steering_angle = self.compute_steering_angle(target_point, position, heading)
        return steering_angle, target_point
