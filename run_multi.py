import json
import time
import os
import sys
from pathlib import Path
from queue import Queue
from argparse import ArgumentParser
from datetime import datetime

import cv2
import numpy as np
import carla

from autopilot_multi import DrivingModel
from control import RegulatedPurePursuit
from mcap_logger import McapLogger
from mpc import MPC
from utils import PID


def get_signed_speed(vehicle):
    velocity = vehicle.get_velocity()  # Get the velocity vector
    forward_vector = vehicle.get_transform().get_forward_vector()  # Get the forward direction

    # Project the velocity onto the forward vector to get signed speed
    speed = velocity.x * forward_vector.x + velocity.y * forward_vector.y + velocity.z * forward_vector.z
    return speed  # Returns positive for forward, negative for reverse


def get_surface_type(vehicle):
    """raycast from vehicle downwards to look for surface type"""
    vehicle_transform = vehicle.get_location()
    world = vehicle.get_world()
    ray_offset = 1.0  # Start ray slightly above the wheel position
    ray_depth = 2.0  # End ray slightly below the wheel position
    p = vehicle_transform
    start_point = carla.Location(p.x, p.y, p.z + ray_offset)
    end_point = carla.Location(p.x, p.y, p.z - ray_depth)
    # world.debug.draw_line(start_point, end_point, thickness=0.1, color=carla.Color(255, 0, 0), life_time=0.25)
    hit_results = world.cast_ray(start_point, end_point)
    ordered_surfaces = list(filter(lambda x: x.label not in (["Car", "NONE"]), hit_results))
    if len(ordered_surfaces) == 0:
        return None
    surface_type = str(ordered_surfaces[1].label).lower()
    if surface_type == "sidewalks":
        return "sidewalk"
    return surface_type


def build_idxs(max_val: float, size: int):
    """Quadratically space out points https://github.com/commaai/openpilot/blob/7d3ad941bc4ba4c923af7a1d7b48544bfc0d3e13/selfdrive/common/modeldata.h#L14-L25"""
    return np.array([max_val * ((i / (size - 1)) ** 2) for i in range(size)])


class CarlaEnv:

    def __init__(self, model, controller: RegulatedPurePursuit, n_steps=None, should_log=False, exp_prefix="run"):
        client = carla.Client("localhost", 2000)
        self.model = model
        self.controller = controller
        self.actors = []
        self.n_steps = n_steps
        # self.pid_throttle = PID(0.375, 0.1, 0)
        self.pid_throttle = PID(0.5, 0.1, 0)
        self.pid_steering = PID(1.0, 0.1, 0)
        self.collision_event = None

        # logging
        self.should_log = should_log
        #        if self.should_log:
        self.output_dir_base = Path("./output/runs/")
        self.run_id = f"{exp_prefix}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.output_dir = self.output_dir_base / self.run_id
        print(f"Logging to {self.output_dir}")
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # ENV
        # ... load world
        self.world = client.get_world()
        # print(self.world.get_weather())
        # self.world.set_weather(
        #     carla.WeatherParameters(
        #         cloudiness=20.000000,
        #         precipitation=0.000000,
        #         precipitation_deposits=0.000000,
        #         wind_intensity=10.000000,
        #         sun_azimuth_angle=300.000000,
        #         sun_altitude_angle=45.000000,
        #         fog_density=2.000000,
        #         fog_distance=0.750000,
        #         fog_falloff=0.100000,
        #         wetness=0.000000,
        #         scattering_intensity=1.000000,
        #         mie_scattering_scale=0.030000,
        #         rayleigh_scattering_scale=0.033100,
        #         dust_storm=0.000000,
        #     )
        # )
        # weather
        # self.world.set_weather(
        #     carla.WeatherParameters(
        #         cloudiness=10.000000,
        #         precipitation=0.000000,
        #         precipitation_deposits=10.000000,
        #         wind_intensity=30.000000,
        #         sun_azimuth_angle=150.000000,
        #         sun_altitude_angle=60.000000,
        #         fog_density=40.000000,
        #         fog_distance=60.000000,
        #         fog_falloff=2.000000,
        #         wetness=30.000000,
        #         scattering_intensity=1.000000,
        #         mie_scattering_scale=0.030000,
        #         rayleigh_scattering_scale=0.033100,
        #         dust_storm=0.000000,
        #     )
        # )
        # self.world.set_weather(
        #     carla.WeatherParameters(
        #         cloudiness=10.0,
        #         precipitation=0.000000,
        #         precipitation_deposits=0.000000,
        #         wind_intensity=10.0,
        #         sun_azimuth_angle=180.000000,
        #         sun_altitude_angle=30.000000,
        #         fog_density=2.000000,
        #         fog_distance=0.750000,
        #         fog_falloff=0.100000,
        #         wetness=0.000000,
        #         scattering_intensity=1.000000,
        #         mie_scattering_scale=0.030000,
        #         rayleigh_scattering_scale=0.033100,
        #         dust_storm=0.000000,
        #     )
        # )
        self.world.set_weather(
            carla.WeatherParameters(
                cloudiness=50,
                sun_altitude_angle=20.0,
                scattering_intensity=0.0,
            )
        )

        # ... grab map
        try:
            self.map = self.world.get_map()
        except RuntimeError as error:
            print("RuntimeError: {}".format(error))
            print("  The server could not send the OpenDRIVE (.xodr) file:")
            print("  Make sure it exists, has the same name of your town, and is correct.")
            sys.exit(1)

        # EGO
        # ... spawn ego
        bps = self.world.get_blueprint_library().filter("vehicle.coco.one")
        if len(bps) != 1:
            raise ValueError("Couldn't find any blueprints with the specified filters")
        blueprint = bps[0]
        blueprint.set_attribute("role_name", "hero")
        # TODO(Brad): Max speed

        # Town 1
        # spawn_point = carla.Transform(carla.Location(84, 120, 1), carla.Rotation(0, 100, 0))
        # spawn_point = carla.Transform(carla.Location(140, 63, 1), carla.Rotation(0, 10, 0))  # obstacle course
        # spawn_point = carla.Transform(carla.Location(149, 46, 1), carla.Rotation(0, -90, 0))  # car on sidewalk
        # spawn_point = carla.Transform(carla.Location(162, 11, 1), carla.Rotation(0, 80, 0))  # low contrast obstacles
        # spawn_point = carla.Transform(carla.Location(215, 187, 1), carla.Rotation(0, 180, 0))
        # Town 4(?)
        # spawn_point = carla.Transform(carla.Location(68, -192, 1), carla.Rotation(0, -100, 0))

        # Town 10
        # spawn_point = carla.Transform(carla.Location(-100, 134, 1), carla.Rotation(0, 200, 0))
        # spawn_point = carla.Transform(carla.Location(-100, 134, 1), carla.Rotation(0, 220, 0))
        #        spawn_point = carla.Transform(carla.Location(-64, 121, 1), carla.Rotation(0, 160, 0))

        # Town 3
        # spawn_point = carla.Transform(carla.Location(83.5, 39.8, 3), carla.Rotation(0, 180, 0))
        # case 000 - mild turn and stop for fence
        # spawn_point = carla.Transform(carla.Location(147.4, 50.26, 0.81), carla.Rotation(-2.11, 180, 0))
        # case 001 - roundabout and stop for fence
        # spawn_point = carla.Transform(carla.Location(90.38, 42.98, 0.62), carla.Rotation(-0.76, -152.25, 0.0))
        # case 003 - slight curve and stop for car
        spawn_point = carla.Transform(carla.Location(115.16, 120.39, 1.31), carla.Rotation(0.0, -1.23, 0.0))
        # case 006 - go around car
        # spawn_point = carla.Transform(carla.Location(150.65, 71.14, 0.67), carla.Rotation(-1.96, -179.14, 0.0))
        # spawn_point = carla.Transform(carla.Location(150.65, 71.14, 0.67), carla.Rotation(-1.96, 0, 0.0))
        # case 007 - stay on sidewalk
        # spawn_point = carla.Transform(carla.Location(10.9, 45.65, 1.39), carla.Rotation(0.0, -90.56, 0.0))
        # case 008 - stay on sidewalk
        # spawn_point = carla.Transform(carla.Location(-94.17, 146.99, 1.12), carla.Rotation(0.0, 90, 0.0))

        # drift case (TODO): brad add drif tot bot
        # spawn_point = carla.Transform(carla.Location(-46.16, 213.66, 0.64), carla.Rotation(0.00, 5.03, 0.00))

        # car test
        # spawn_point = carla.Transform(carla.Location(169.24, 72.90, 1.57), carla.Rotation(0.06, 89.07, 0.00))
        # spawn_point = carla.Transform(carla.Location(175.18, 84.88, 0.64), carla.Rotation(3.25, 115.50, 0.00))
        # spawn_point = carla.Transform(carla.Location(155.88, 124.35, 1.56), carla.Rotation(-0.64, -58.46, 0.00))
        # spawn_point = carla.Transform(carla.Location(157.16, 112.93, 1.17), carla.Rotation(-2.98, -41.03, 0.00))
        # random
        # l = self.world.get_random_location_from_navigation()
        # l.z += 1
        # spawn_point = carla.Transform(l, carla.Rotation(0, 0, 0))
        print(spawn_point)

        self.player = self.world.try_spawn_actor(blueprint, spawn_point)
        if self.player is None:
            raise ValueError("Could not spawn actor")
        self.actors.append(self.player)

        # ... sensors
        def img_callback(queue: Queue, image):
            # Array of BGRA 32-bit pixels
            img_bgra = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            img_bgra = np.reshape(img_bgra, (image.height, image.width, 4))
            img_rgb = img_bgra[:, :, :3][:, :, ::-1]
            queue.put((image.timestamp, img_rgb.copy()))

        self.cam_names = ["front", "left", "right"]
        self.img_queues = {cam_name: None for cam_name in self.cam_names}
        self.img_prev = {cam_name: None for cam_name in self.cam_names}

        # setup main camera
        blueprint = self.world.get_blueprint_library().find("sensor.camera.rgb")
        blueprint.set_attribute("image_size_x", "720")
        blueprint.set_attribute("image_size_y", "1280")
        blueprint.set_attribute("fov", "80")
        transform = carla.Transform(carla.Location(x=0.3768, z=0.4717))  # TODO(Brad): this is relative to the world origin in blender
        sensor = self.world.spawn_actor(blueprint, transform, attach_to=self.player)
        self.actors.append(sensor)
        self.img_queues["front"] = Queue()
        sensor.listen(lambda img: img_callback(self.img_queues["front"], img))

        # left cam
        blueprint = self.world.get_blueprint_library().find("sensor.camera.rgb")
        blueprint.set_attribute("image_size_x", "1280")
        blueprint.set_attribute("image_size_y", "720")
        blueprint.set_attribute("fov", "80")
        transform = carla.Transform(carla.Location(x=0.29812, y=-0.247793, z=0.4717), carla.Rotation(0, -45, 0))
        sensor = self.world.spawn_actor(blueprint, transform, attach_to=self.player)
        self.actors.append(sensor)
        self.img_queues["left"] = Queue()
        sensor.listen(lambda img: img_callback(self.img_queues["left"], img))

        # right cam
        blueprint = self.world.get_blueprint_library().find("sensor.camera.rgb")
        blueprint.set_attribute("image_size_x", "1280")
        blueprint.set_attribute("image_size_y", "720")
        blueprint.set_attribute("fov", "80")
        transform = carla.Transform(carla.Location(x=0.29812, y=0.247793, z=0.4717), carla.Rotation(0, 45, 0))
        sensor = self.world.spawn_actor(blueprint, transform, attach_to=self.player)
        self.actors.append(sensor)
        self.img_queues["right"] = Queue()
        sensor.listen(lambda img: img_callback(self.img_queues["right"], img))

        # setup follow cam
        bp_follow_cam = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp_follow_cam.set_attribute("image_size_x", "1280")
        bp_follow_cam.set_attribute("image_size_y", "720")
        bp_follow_cam.set_attribute("fov", "60")
        transform = carla.Transform(carla.Location(x=-5, z=2), carla.Rotation(-10, 0, 0))
        follow_cam = self.world.spawn_actor(bp_follow_cam, transform, attach_to=self.player)
        self.actors.append(follow_cam)
        self.follow_cam_queue = Queue()
        follow_cam.listen(lambda img: img_callback(self.follow_cam_queue, img))

        # collision sensor
        def on_collision(event):
            self.collision_event = event

        collision_sensor_bp = self.world.get_blueprint_library().find("sensor.other.collision")
        collision_sensor = self.world.spawn_actor(collision_sensor_bp, carla.Transform(), attach_to=self.player)
        collision_sensor.listen(lambda event: on_collision(event))
        self.actors.append(collision_sensor)

    def loop(self):
        # setup synch mode
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        if not settings.synchronous_mode:
            settings.synchronous_mode = True
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
            settings.max_substeps = 10
            settings.fixed_delta_seconds = 0.05
        self.world.apply_settings(settings)

        # flush queues
        for cam_name in self.cam_names:
            print(f"{cam_name}: {self.img_queues[cam_name].qsize()}")
            q = self.img_queues[cam_name]
            with q.mutex:
                q.queue.clear()
            print(f"{cam_name}: {self.img_queues[cam_name].qsize()}")

        with McapLogger(str(self.output_dir / f"mcap-data")) as logger:
            step = 0
            while True:
                if self.n_steps is not None and step > self.n_steps:
                    break

                self.world.tick()

                for cam_name in self.cam_names:
                    if self.img_queues[cam_name].qsize() > 1:
                        while self.img_queues[cam_name].qsize() != 1:
                            self.img_queues[cam_name].get()
                    # print(f'{cam_name}: {self.img_queues[cam_name].qsize()}')

                has_cams = True
                imgs = {cam_name: self.img_queues[cam_name].get()[1] for cam_name in self.cam_names}
                for cam_name in self.cam_names:
                    if imgs[cam_name] is None:
                        print(f"Missing {cam_name} img")
                        has_cams = False
                if not has_cams:
                    continue

                for name, img in imgs.items():
                    cv2.imwrite(f"/tmp/cam_{name}.jpg", img[:, :, ::-1].copy())
                sys.exit(0)

                prev_imgs = self.img_prev.copy()  # {cam_name: self.img_prev[cam_name].copy() for cam_name in self.cam_names}
                self.img_prev = {cam_name: imgs[cam_name].copy() for cam_name in self.cam_names}
                has_cams = True
                for cam_name in self.cam_names:
                    if prev_imgs[cam_name] is None:
                        print(f"Missing prev {cam_name} img")
                        has_cams = False
                if not has_cams:
                    continue

                # crop and run inference
                curr_speed = get_signed_speed(self.player)
                front_input = np.concatenate([prev_imgs["front"].copy(), imgs["front"].copy()], axis=2)
                left_input = np.concatenate([prev_imgs["left"].copy(), imgs["left"].copy()], axis=2)
                right_input = np.concatenate([prev_imgs["right"].copy(), imgs["right"].copy()], axis=2)
                results, frames = model.run(front_input, left_input, right_input)
                plan_results = results["plans"]

                # prev imgs
                self.img_prev = {cam_name: imgs[cam_name].copy() for cam_name in self.cam_names}

                # TODO(Brad): compute control at constant speed
                plan = plan_results["best_plan"]
                pred_speed = results["pose"][0]
                # detections = results["detections"]
                # detect_dict = dict(
                #     box=detections[:, 0:4].tolist(),
                #     conf=detections[:, 4].tolist(),
                #     class_id=detections[:, 5].tolist(),
                # )
                # detect_str = json.dumps(detect_dict)

                # # # pure pursuit
                # # steering_angle_rad, _ = self.controller.control(plan, np.array([0, 0]), 0, curr_speed)
                # # steering_angle = steering_angle_rad / np.radians(20)
                # # steer_cmd = -1 * steering_angle
                # # target_speed = 2

                # # MPC
                x_pts, y_pts = plan[:, 0], plan[:, 1]
                _, _, x_sol, u_sol = self.controller.run(np.array([0, 0, 0, curr_speed, 0]), x_pts, y_pts)
                _, _, _, mpc_v, mpc_phi = x_sol[3, :]
                steer_cmd = -1 * (mpc_phi / np.radians(20))
                target_speed = mpc_v
                # target_speed = 2.0

                if step < 100:
                    target_speed = 2
                    steer_cmd = 0

                # # throttle pid
                throttle = self.pid_throttle.update(setpoint=target_speed, actual=curr_speed, dt=settings.fixed_delta_seconds)
                self.player.apply_control(carla.VehicleControl(throttle=throttle, steer=steer_cmd))  # [left , right] [-1, 1]

                surface_type = get_surface_type(self.player)
                collision, collision_with = False, None
                if self.collision_event is not None:
                    collision = True
                    collision_with = self.collision_event.other_actor.type_id  # TODO(Brad); clean this up
                    self.collision_event = None
                print(
                    f"[step {step}/{self.n_steps}] c: {collision} ({collision_with}) / surf: {surface_type} / {target_speed:0.2f} target speed / {throttle:0.2f} throttle / {curr_speed=:0.2f} m/s / pred_steer={steer_cmd:0.2f} deg",
                    end="\t\r",
                )
                step += 1

                # log
                if self.should_log:
                    # images
                    for cam_name, img in frames.items():
                        logger.log_image(f"/model/input/{cam_name}", (img[:, :, 3:6] * 255).astype(np.uint8))
                    logger.log_image("/camera/follow", self.follow_cam_queue.get()[1])

                    # perf metrics
                    logger.log_scalar("/perf/terrain_type", surface_type)
                    logger.log_scalar("/perf/collision", 1 if collision else 0)

                    # speed
                    logger.log_scalar("/speed/ground_truth", float(curr_speed))
                    logger.log_scalar("/model/output/pred_speed", float(pred_speed))

                    # control
                    logger.log_scalar("/control/target_speed", float(target_speed))
                    logger.log_scalar("/control/target_steering", float(steer_cmd))
                    logger.log_scalar("/control/throttle_pid/output", float(throttle))

                    # # detections
                    # logger.log_scalar("/model/detections", detect_str)

                    # plans
                    logger.log_path("/model/output/best_plan", plan)
                    for i, p in enumerate(plan_results["pred_plans"]):
                        logger.log_path(f"/model/output/plan{i}", p)

                    # mpc plan
                    logger.log_path("/control/mpc/plan", x_sol[:, 0:2])

    def cleanup(self):
        print(f"Killing {len(self.actors)} actors")
        for a in self.actors[::-1]:
            a.destroy()
        self.world.apply_settings(self.original_settings)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--model", type=str, default="./models/driving_model.onnx")
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--exp-prefix", type=str, default="run")
    parser.add_argument("--img-h", type=int, default=128)
    parser.add_argument("--img-w", type=int, default=256)
    args = parser.parse_args()

    model = DrivingModel(args.model, img_size_wh=(args.img_w, args.img_h))
    controller = MPC()
    # controller = RegulatedPurePursuit(
    #     lookahead_base=1.0,
    #     lookahead_gain=0.1,
    #     max_lookahead=2.0,
    #     wheelbase=0.46,
    #     max_steering_angle_degrees=20,
    # )
    env = CarlaEnv(
        model,
        controller,
        n_steps=args.n_steps,
        should_log=args.log,
        exp_prefix=args.exp_prefix,
    )

    try:
        env.loop()
    finally:
        print("Cleaning up")
        env.cleanup()
