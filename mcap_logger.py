import time
from typing import Any

import cv2
import rosbag2_py
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float64, Int64, String
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped


class McapLogger:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.writer = None

        self.writer = rosbag2_py.SequentialWriter()
        self.writer.open(
            rosbag2_py.StorageOptions(uri=self.filepath, storage_id="mcap"),
            rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
        )

    def log(self, topic: str, msg_type_str: str, data: Any):
        self.writer.create_topic(rosbag2_py.TopicMetadata(name=topic, type=msg_type_str, serialization_format="cdr"))
        timestamp = int(time.time() * 1e9)
        self.writer.write(topic, serialize_message(data), timestamp)

    def log_image(self, topic, img, is_rgb=True):
        if is_rgb:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 50]
        ok, data = cv2.imencode(".jpg", img, encode_params)
        if ok:
            img = CompressedImage()
            img.format = "jpg"
            img.data = data.tobytes()
            self.log(topic, "sensor_msgs/msg/CompressedImage", img)
        else:
            print("Failed to log image")

    def log_scalar(self, topic, data: Any):
        msg_type_str = ""
        msg = None
        if isinstance(data, float):
            msg_type_str = "std_msgs/msg/Float64"
            msg = Float64()
            msg.data = data
        elif isinstance(data, int):
            msg_type_str = "std_msgs/msg/Int64"
            msg = Int64()
            msg.data = data
        elif isinstance(data, str):
            msg_type_str = "std_msgs/msg/String"
            msg = String()
            msg.data = data
        else:
            raise ValueError("Unsupported type for scalar")
        self.log(topic, msg_type_str, msg)

    def log_path(self, topic, data: Any, frame_id="base_link_ground"):
        msg_type_str = "nav_msgs/msg/Path"
        msg = Path()
        msg.header.frame_id = frame_id

        for i in range(data.shape[0]):
            pose = PoseStamped()
            pose.header.frame_id = frame_id
            pose.pose.position.x = float(data[i, 0])
            pose.pose.position.y = float(data[i, 1])
            msg.poses.append(pose)

        self.log(topic, msg_type_str, msg)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        del self.writer


# Example Usage
if __name__ == "__main__":
    import std_msgs.msg as std_msgs

    with McapLogger("mcap-test") as logger:
        msg = std_msgs.String()
        msg.data = "Hello, MCAP!"
        logger.log("/chatter", "std_msgs/msg/String", msg)

        temp_msg = std_msgs.Float64()
        temp_msg.data = 23.5
        logger.log("/sensor/temperature", "std_msgs/msg/Float64", temp_msg)

        count_msg = std_msgs.Int64()
        count_msg.data = 42
        logger.log("/sensor/count", "std_msgs/msg/Int64", count_msg)
