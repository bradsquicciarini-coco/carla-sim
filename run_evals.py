# TODO(Brad): Load tests
from argparse import ArgumentParser
import json
import os
from queue import Queue
from typing import Literal
import carla
import cv2
import numpy as np

from autopilot import DrivingModel
from mpc import MPC
from utils import PID


def img_callback(queue: Queue, image):
    # Array of BGRA 32-bit pixels
    img_bgra = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
    img_bgra = np.reshape(img_bgra, (image.height, image.width, 4))
    img_rgb = img_bgra[:, :, :3][:, :, ::-1]
    queue.put((image.timestamp, img_rgb.copy()))


class Agent:
    def __init__(self, world: carla.World, model_path: str, constant_speed=None, jumpstart=None, coldstart=None):
        self.world = world
        # self.model = DrivingModel(model_path, img_size_wh=(256, 128), crop_xy=(104, 561), crop_wh=(512, 256))
        # self.model = DrivingModel(model_path, img_size_wh=(256, 128), crop_xy=(0, 500), crop_wh=(720, 360))
        self.model = DrivingModel(model_path, crop_xy=(64, 96), crop_wh=(352, 128), num_pts=10, M=5)

        self.controller = MPC(build_dir="/tmp/mpc_test")
        self.pid_throttle = PID(3, 0.5, 0.00)
        self.constant_speed = constant_speed
        self.actor_object = None
        self.actors = []

        self.queue_cam_main = Queue()
        self.queue_cam_follow = Queue()
        self.queue_collision = Queue()
        self.jumpstart = jumpstart
        self.coldstart = coldstart
        self.step = 0
        self.feature_buffer = np.zeros((1, 36, 256), dtype=np.float32)
        self.prev_img = None

    def try_spawn(self, spawn_point: carla.Transform):
        bps = self.world.get_blueprint_library().filter("vehicle.coco.one")
        blueprint = bps[0]
        blueprint.set_attribute("role_name", "hero")
        self.actor_object = self.world.try_spawn_actor(blueprint, spawn_point)
        if self.actor_object is None:
            raise ValueError("Could not spawn actor")

        self.__spawn_sensors()

    def destroy(self):
        self.actor_object.destroy()
        for a in self.actors:
            a.destroy()

    def tick(self, dt):
        if self.actor_object is None:
            raise ValueError("Must call try_spawn() before ticking")

        # follow cam
        follow_cam_img = None
        if not self.queue_cam_follow.empty():
            _, follow_cam_img = self.queue_cam_follow.get()

        # model inference
        # TODO(Brad): prob should drain all queues here
        if self.queue_cam_main.empty():
            return
        _, cur_img = self.queue_cam_main.get()
        if self.prev_img is None or cur_img is None:
            self.prev_img = cur_img.copy()
            return

        model_output, _ = self.model.run(self.prev_img, cur_img, self.feature_buffer)
        self.feature_buffer = np.concatenate([self.feature_buffer[:, 1:, :], model_output["feat"].reshape(1, 1, -1)], axis=1)

        plan = model_output["plans"]["best_plan"]
        self.prev_img = cur_img.copy()

        # Control
        current_speed = self.__get_speed()
        x_pts, y_pts = plan[:, 0], plan[:, 1]
        _, _, x_sol, u_sol = self.controller.run(np.array([0, 0, 0, current_speed, 0]), x_pts, y_pts)
        _, _, _, mpc_v, mpc_phi = x_sol[3, :]

        steer_cmd = -1 * (mpc_phi / np.radians(20))
        # drift
        # steer_cmd = -1 * ((mpc_phi - np.radians(-0.5)) / np.radians(20))
        target_speed = mpc_v
        if self.constant_speed:
            target_speed = self.constant_speed
        if self.jumpstart is not None and self.step < self.jumpstart:
            target_speed = 2.5
        if self.coldstart is not None and self.step < self.coldstart:
            target_speed = 0
        throttle = self.pid_throttle.update(setpoint=target_speed, actual=current_speed, dt=dt)
        throttle = max(0, min(1, throttle))
        self.actor_object.apply_control(carla.VehicleControl(throttle=throttle, steer=steer_cmd))  # throttle [0, 1], steer [-1, 1] (left, right)

        # environmental stuff
        surface_type = self.__get_surface_type()
        collision_event = None if self.queue_collision.empty() else self.queue_collision.get()

        self.step += 1

        return dict(
            model_output=model_output,
            speed=current_speed,
            surface_type=surface_type,
            collision_event=collision_event,
            control_output=dict(x_sol=x_sol, u_sol=u_sol, throttle=throttle, steer=steer_cmd),
            follow_cam_img=follow_cam_img,
        )

    def flush(self):
        # flush queues
        queues = [dict(name="main", q=self.queue_cam_main), dict(name="follow", q=self.queue_cam_follow)]
        for q_dict in queues:
            # print(f"{q_dict['name']}: {q_dict['q'].qsize()}")
            q = q_dict["q"]
            with q.mutex:
                q.queue.clear()
            # print(f"{q_dict['name']}: {q_dict['q'].qsize()}")

    def __spawn_sensors(self):
        # main camera
        blueprint = self.world.get_blueprint_library().find("sensor.camera.rgb")
        # coco1
        # blueprint.set_attribute("image_size_x", "720")
        # blueprint.set_attribute("image_size_y", "1280")
        # blueprint.set_attribute("fov", "80")
        # NOTE(Brad): undistorted camera has different FOV then our makeshift distorted one. This is super important to get right b/c it drastically changes
        # camera geometry
        # blueprint.set_attribute("fov", "97")
        # blueprint.set_attribute("sensor_tick", "1.0")

        # cropped coco 1.5
        blueprint.set_attribute("image_size_x", "480")
        blueprint.set_attribute("image_size_y", "270")
        blueprint.set_attribute("fov", "111")

        # TODO(Brad): this is relative to the world origin in blender -.- (should fix the model)
        transform = carla.Transform(carla.Location(x=0.3768, z=0.4717))
        main_camera = self.world.spawn_actor(blueprint, transform, attach_to=self.actor_object)
        self.actors.append(main_camera)
        main_camera.listen(lambda img: img_callback(self.queue_cam_main, img))

        # follow cam
        bp_follow_cam = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp_follow_cam.set_attribute("image_size_x", "1280")
        bp_follow_cam.set_attribute("image_size_y", "720")
        bp_follow_cam.set_attribute("fov", "60")
        transform = carla.Transform(carla.Location(x=-5, z=2), carla.Rotation(-10, 0, 0))
        follow_cam = self.world.spawn_actor(bp_follow_cam, transform, attach_to=self.actor_object)
        self.actors.append(follow_cam)
        follow_cam.listen(lambda img: img_callback(self.queue_cam_follow, img))

        # collision
        collision_sensor_bp = self.world.get_blueprint_library().find("sensor.other.collision")
        collision_sensor = self.world.spawn_actor(collision_sensor_bp, carla.Transform(), attach_to=self.actor_object)
        collision_sensor.listen(lambda event: self.queue_collision.put(event))
        self.actors.append(collision_sensor)

    def __get_speed(self):
        velocity = self.actor_object.get_velocity()  # Get the velocity vector
        forward_vector = self.actor_object.get_transform().get_forward_vector()  # Get the forward direction

        # Project the velocity onto the forward vector to get signed speed
        speed = velocity.x * forward_vector.x + velocity.y * forward_vector.y + velocity.z * forward_vector.z
        return speed  # Returns positive for forward, negative for reverse

    def __get_surface_type(self):
        """raycast from vehicle downwards to look for surface type"""
        vehicle_transform = self.actor_object.get_location()
        ray_offset = 1.0  # Start ray slightly above the wheel position
        ray_depth = 2.0  # End ray slightly below the wheel position
        p = vehicle_transform
        start_point = carla.Location(p.x, p.y, p.z + ray_offset)
        end_point = carla.Location(p.x, p.y, p.z - ray_depth)
        # world.debug.draw_line(start_point, end_point, thickness=0.1, color=carla.Color(255, 0, 0), life_time=0.25)
        hit_results = self.world.cast_ray(start_point, end_point)
        ordered_surfaces = list(filter(lambda x: str(x.label) not in (["Car", "NONE"]), hit_results))
        if len(ordered_surfaces) == 0:
            return None
        surface_type = str(ordered_surfaces[0].label).lower()
        if surface_type == "sidewalks":
            return "sidewalk"
        return surface_type


class CarlaEnv:

    def __init__(
        self,
        host="localhost",
        port=2000,
    ):
        self.client = carla.Client(host, port)
        self.world = None

    def run(
        self,
        output_dir: str,
        model_path: str,
        map_name: str,
        spawn_point: carla.Transform,
        goal_point: carla.Transform,
        goal_tolerance=2.0,
        end_condition: Literal["stop"] | Literal["goal"] = "goal",
        constant_speed=None,
        max_steps=1000,
        cache=True,
        save_imgs=False,
        print_prefix=None,
        weather: carla.WeatherParameters | None = None,
        jumpstart=None,
        coldstart=None,
    ):

        # world
        if not cache or self.world is None:
            self.world = self.client.load_world(map_name)
        original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        if not settings.synchronous_mode:
            settings.synchronous_mode = True
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
            settings.max_substeps = 10
            settings.fixed_delta_seconds = 0.05
        self.world.apply_settings(settings)

        if weather:
            self.world.set_weather(weather)

        # agent
        speeds = []
        on_sidewalk = []
        collisions = []
        imgs = []
        distance_from_goal = -1
        stalled_count = 0
        not_sidewalk_count = 0
        exit_reason = "timeout"
        TIMEOUT_THRESHOLD = 5 * 20
        STALLED_SPEED_THRESHOLD = 0.01
        try:
            agent = Agent(self.world, model_path, constant_speed=constant_speed, jumpstart=jumpstart, coldstart=coldstart)
            agent.try_spawn(spawn_point)

            agent.flush()

            # loop
            step = 0
            while step < max_steps:
                self.world.tick()
                tick_result = agent.tick(settings.fixed_delta_seconds)
                if tick_result:
                    speed = tick_result["speed"]
                    surface_type = tick_result["surface_type"]
                    collision_event = tick_result["collision_event"]
                    distance_from_goal = agent.actor_object.get_transform().location.distance(goal_point.location)
                    msg = ""
                    if print_prefix:
                        msg += print_prefix
                    msg += f"[{str(step).zfill(4)}] goal dist: {distance_from_goal:0.2f} / speed: {speed:0.2f} / surface: {surface_type} / collision: {collision_event is not None}"
                    print(msg, end="\033[K\r")

                    speeds.append(speed)
                    on_sidewalk.append(1 if surface_type == "sidewalk" else 0)
                    collisions.append(0 if collision_event is None else 1)
                    imgs.append(tick_result["follow_cam_img"])

                    # track some things
                    not_sidewalk_count = not_sidewalk_count + 1 if surface_type != "sidewalk" else 0
                    collision_count = collision_count + 1 if collision_event is not None else 0
                    stalled_count = stalled_count + 1 if speed < STALLED_SPEED_THRESHOLD else 0

                    # exit conditions
                    if distance_from_goal < goal_tolerance and collision_count == 0:
                        if end_condition == "goal":
                            exit_reason = "success"
                            break
                        elif end_condition == "stop" and stalled_count > TIMEOUT_THRESHOLD:
                            exit_reason = "success"
                            break
                    else:
                        if collision_count > TIMEOUT_THRESHOLD:
                            exit_reason = "collision"
                            break
                        elif not_sidewalk_count > TIMEOUT_THRESHOLD:
                            exit_reason = "off_sidewalk"
                            break
                        elif stalled_count > TIMEOUT_THRESHOLD:
                            exit_reason = "stalled"
                            break
                step += 1

        finally:
            self.world.apply_settings(original_settings)
            if agent is not None:
                agent.destroy()

        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        # write out
        if save_imgs:
            for i, img in enumerate(imgs):
                if img is not None:
                    cv2.imwrite(os.path.join(output_dir, f"{str(i).zfill(4)}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        on_sidewalk_arr = np.array(on_sidewalk)
        collision_arr = np.array(collisions)
        avg_speed = np.array(speeds).mean()
        sidewalk_time = np.sum(on_sidewalk_arr) / on_sidewalk_arr.size
        collision_time = np.sum(collision_arr) / collision_arr.size

        reached_goal = distance_from_goal < goal_tolerance

        return dict(
            avg_speed=avg_speed,
            sidewalk_time=sidewalk_time,
            collision_time=collision_time,
            distance_from_goal=distance_from_goal,
            reached_goal=reached_goal,
            exit_reason=exit_reason,
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--model", type=str, default="./models/driving_model.onnx")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--test-file", type=str, required=True)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--jumpstart", type=int, default=None)
    parser.add_argument("--coldstart", type=int, default=None)
    parser.add_argument("--constant-speed", type=float, default=None)
    parser.add_argument("--include", type=str)
    parser.add_argument("--exclude", type=str)
    parser.add_argument("--save-imgs", action="store_true", default=False)
    args = parser.parse_args()

    # load tests
    with open(args.test_file, "r") as f:
        test_data = json.load(f)
    map_name = test_data["map"]
    cases = test_data["cases"]
    if args.include:
        cases = list(filter(lambda x: args.include in x["id"], cases))
    if args.exclude:
        exclude_list = [c for c in args.exclude.strip().split(",")]
        cases = list(filter(lambda x: x["id"] not in exclude_list, cases))

    print(f"There are {len(cases)} cases")

    # load env
    env = CarlaEnv()

    # TODO(Brad): Run in different weather scenarios
    for test_case in cases:
        for w_id, weather_params in test_data["weather_presets"].items():
            test_id = test_case["id"]
            desc = test_case["description"]
            spawn_point = carla.Transform(carla.Location(*test_case["start"]["xyz"]), carla.Rotation(*test_case["start"]["pyr"]))
            goal_point = carla.Transform(carla.Location(*test_case["end"]["xyz"]), carla.Rotation(*test_case["end"]["pyr"]))
            goal_condition = test_case["goal_condition"]
            weather = carla.WeatherParameters(**weather_params)

            # TODO(Brad): Run test
            result = env.run(
                output_dir=os.path.join(args.output_dir, test_id, w_id),
                model_path=args.model,
                map_name=map_name,
                weather=weather,
                max_steps=args.max_steps,
                spawn_point=spawn_point,
                goal_point=goal_point,
                constant_speed=args.constant_speed,
                save_imgs=args.save_imgs,
                end_condition=goal_condition,
                jumpstart=args.jumpstart,
                coldstart=args.coldstart,
                print_prefix=f"{test_id} {w_id} {desc} - ",
            )
            print("\033[K", end="\r")
            end_emoji = "❌" if result["exit_reason"] != "success" else "✅"
            print(
                f"{test_id} {w_id} {desc} -> exit reason: {end_emoji} {result['exit_reason']} / reached goal: {result['reached_goal']} / goal dist: {result['distance_from_goal']:0.2f} / speed: {result['avg_speed']:.2f} / sidewalk rate: {result['sidewalk_time']:.2f} / collision rate: {result['collision_time']:.2f}"
            )
            # TODO(Brad): save results

        # save results and optionally images
