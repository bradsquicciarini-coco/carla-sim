from pathlib import Path

import onnxruntime as ort
import numpy as np
import cv2


def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    return np.exp(x) / np.sum(np.exp(x), axis=0)


CROPS = dict(
    front=dict(xy=(0, 280), wh=(720, 720)),
    left=dict(xy=(280, 0), wh=(720, 720)),
    right=dict(xy=(280, 0), wh=(720, 720)),
    back=dict(xy=(280, 0), wh=(720, 720)),
)


class DrivingModel:
    def __init__(self, model_path, M=3, num_pts=10, img_size_wh=(256, 256), use_cpu=False):
        self.model_path = Path(model_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        sess_opt = ort.SessionOptions()
        # Configure CUDA provider for FP16
        providers = ["CUDAExecutionProvider"] if not use_cpu else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(model_path, sess_options=sess_opt, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.output_map = {o.name: i for i, o in enumerate(self.sess.get_outputs())}
        self.M = M
        self.num_pts = num_pts
        self.crop_xy = (0, 0)
        self.crop_wh = (720, 720)
        self.img_size_wh = img_size_wh

    def run(self, front_img, left_img, right_img, raw_output=False):
        imgs = {
            cam_name: self.__prepare_frame(
                img,
                crop_xy=CROPS[cam_name]["xy"],
                crop_wh=CROPS[cam_name]["wh"],
            )
            for cam_name, img in [("front", front_img), ("left", left_img), ("right", right_img)]
        }
        model_input = self.__prepare_model_input(imgs)
        output = self.sess.run(None, model_input)
        if raw_output:
            return output
        result = dict(
                plans=self.__parse_plan_output(output[self.output_map["plan"]]),
                pose=output[self.output_map['pose']],
                )
        return result, imgs

    # TODO(Brad): a bunch of ugly transforms to get it into model format
    def __prepare_frame(self, frame, crop_xy, crop_wh):
        frame = frame[crop_xy[1] : crop_xy[1] + crop_wh[1], crop_xy[0] : crop_xy[0] + crop_wh[0], :] / 255.0
        frame = cv2.resize(frame, self.img_size_wh)
        return frame

    def __prepare_model_input(self, imgs):
        return dict(
            front_img=np.expand_dims(np.transpose(imgs["front"], (2, 0, 1)).astype(np.float32), axis=0),
            left_img=np.expand_dims(np.transpose(imgs["left"], (2, 0, 1)).astype(np.float32), axis=0),
            right_img=np.expand_dims(np.transpose(imgs["right"], (2, 0, 1)).astype(np.float32), axis=0),
#            speed=np.array([[speed]], dtype=np.float32),
        )

    def __parse_plan_output(self, output, M=5, num_pts=10):
        M = self.M
        num_pts = self.num_pts
        output = output.reshape(1, M * (num_pts * (2 + 2) + 1))
        pred_plans_reshaped = output.reshape(-1, M, 2 * 2 * num_pts + 1)
        path_conf = softmax(pred_plans_reshaped[0, :, -1])
        paths = pred_plans_reshaped[:, :, :-1].reshape(-1, 2, num_pts, 2)[:, 0, ...]
        best_path = paths[path_conf.argmax()]
        return dict(
            pred_logits=pred_plans_reshaped[0, :, -1],
            pred_confs=path_conf,
            pred_plans=paths,
            best_plan=best_path,
        )
