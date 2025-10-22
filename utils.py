import cv2
import numpy as np
import matplotlib.pyplot as plt
from coco.lib.visualize import draw_path


def distort_image(input_image):
    # Initialize camera matrix and distortion coefficients
    # camera_matrix = np.array([[427.78254471, 0.0, 372.15121816], [0.0, 430.09630661, 642.11760353], [0.0, 0.0, 1.0]])
    camera_matrix = np.array([[430, 0.0, 360], [0.0, 430, 640], [0.0, 0.0, 1.0]])
    camera_matrix_undist = camera_matrix.copy()

    # dist_values = [-0.03902752, 0.05059457, -0.05272288, 0.01720146]
    dist_values = [-0.03902752, 0.05059457, 0, 0]
    distortion_coef = np.array(dist_values).astype(np.float32)
    image_size = (input_image.shape[1], input_image.shape[0])  # (width, height)

    # Generate the distortion map
    points_dist = []
    for y in range(image_size[1]):  # Iterate over height
        for x in range(image_size[0]):  # Iterate over width
            points_dist.append([x, y])

    points_dist = np.array(points_dist, dtype=np.float32).reshape(-1, 1, 2)
    points_undist = cv2.fisheye.undistortPoints(points_dist, camera_matrix, distortion_coef, None, camera_matrix_undist)

    points_undist = points_undist.reshape(-1, 2)
    map_dist_x = np.zeros((image_size[1], image_size[0]), dtype=np.float32)  # (height, width)
    map_dist_y = np.zeros((image_size[1], image_size[0]), dtype=np.float32)  # (height, width)

    for y in range(image_size[1]):  # Iterate over height
        for x in range(image_size[0]):  # Iterate over width
            map_dist_x[y, x] = points_undist[y * image_size[0] + x, 0]
            map_dist_y[y, x] = points_undist[y * image_size[0] + x, 1]

    # Remap the image to distort it
    remapped_image = cv2.remap(input_image, map_dist_x, map_dist_y, interpolation=cv2.INTER_NEAREST)

    # TODO(Brad): crop and resize

    return remapped_image


def visualize_output(results, model_inputs, cur_img, show=False, output_filepath=None):

    fig = plt.figure(figsize=(12, 9))  # W, H
    spec = fig.add_gridspec(3, 3)  # H, W
    ax1 = fig.add_subplot(spec[0:2, 0:2])
    ax2 = fig.add_subplot(spec[2, 0])  # H, W
    ax3 = fig.add_subplot(spec[2, 1])
    ax4 = fig.add_subplot(spec[:, 2])

    # (1) img with path
    best_plan = results["best_plan"]
    plan_3d = np.hstack([best_plan, np.zeros((best_plan.shape[0], 1))])
    img_w_path = draw_path(plan_3d, cur_img.copy())
    ax1.imshow(img_w_path)
    ax1.set_title(f'Current Frame (pred speed: {results["pred_speed"]:.2f} m/s)')
    ax1.axis("off")

    # (2) prev input
    ax2.imshow(model_inputs[0])
    ax2.set_title("network input [previous]")
    ax2.axis("off")

    # (3) current input
    ax3.imshow(model_inputs[1])
    ax3.set_title("network input [current]")
    ax3.axis("off")

    # (4) trajectories
    plans = results["pred_plans"]
    confs = results["pred_confs"]
    best_plan_idx = np.argmax(confs)
    for idx, plan in enumerate(plans):
        alpha = 1 if best_plan_idx == idx else 0.25
        ax4.plot(plan[:, 1], plan[:, 0], "o-", label=f"plan{idx} ({confs[idx]:0.2f})", alpha=alpha)
    ax4.grid()
    ax4.set_title("All plans")
    ax4.set_xlim(2, -2)
    ax4.legend()

    plt.tight_layout()

    if show:
        plt.show(fig)

    if output_filepath:
        fig.savefig(output_filepath)

    plt.close(fig)


class PID:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0
        self.integral = 0

    def update(self, setpoint, actual, dt):
        error = setpoint - actual
        p = self.kp * error
        self.integral += error * dt
        i = self.ki * self.integral
        derivative = (error - self.prev_error) / dt
        d = self.kd * derivative
        output = p + i + d
        self.prev_error = error
        return output
