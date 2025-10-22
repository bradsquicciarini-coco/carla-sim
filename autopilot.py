from pathlib import Path

import onnxruntime as ort
import numpy as np
import cv2


def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    return np.exp(x) / np.sum(np.exp(x), axis=0)


class DrivingModel:
    def __init__(
        self,
        model_path,
        M=3,
        use_cpu=False,
        # num_pts=10,
        # img_size_wh=(256, 128),
        # crop_xy=(104, 561),
        # crop_wh=(512, 256),
        num_pts=16,
        crop_xy=(60, 96),
        crop_wh=(352, 128),
        img_size_wh=(352, 128),
    ):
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
        self.crop_xy = crop_xy
        self.crop_wh = crop_wh
        self.img_size_wh = img_size_wh

    def run(self, prev_frame, cur_frame, feature_buffer, raw_output=False):
        prev_frame_transformed = self.__prepare_frame(prev_frame)
        cur_frame_transformed = self.__prepare_frame(cur_frame)
        model_input = self.__prepare_model_input(prev_frame_transformed, cur_frame_transformed)
        output = self.sess.run(None, {"input": model_input, "feature_buffer": feature_buffer})
        if raw_output:
            return output
        result = dict(
            plans=self.__parse_plan_output(output[self.output_map["plan"]]),
            feat=output[self.output_map["feat_out"]],
            speed=output[self.output_map["pose"]][0],
            detections=self.__postprocess_detections(output[self.output_map["detect"]].transpose(0, 2, 1), nc=5, max_det=300),
        )
        return result, (prev_frame_transformed, cur_frame_transformed)

    # TODO(Brad): a bunch of ugly transforms to get it into model format
    def __prepare_frame(self, frame):
        crop_xy = self.crop_xy
        crop_wh = self.crop_wh
        frame = frame[crop_xy[1] : crop_xy[1] + crop_wh[1], crop_xy[0] : crop_xy[0] + crop_wh[0], :] / 255.0
        frame = cv2.resize(frame, self.img_size_wh)
        return frame

    def __prepare_model_input(self, prev_frame, cur_frame):
        return np.expand_dims(
            np.concatenate(
                [
                    # HWC -> CHW
                    np.transpose(prev_frame, (2, 0, 1)).astype(np.float32),
                    np.transpose(cur_frame, (2, 0, 1)).astype(np.float32),
                ],
                axis=0,
            ),
            axis=0,
        )

    def __parse_plan_output(self, output, M=5, num_pts=10, pose_width=3):
        M = self.M
        num_pts = self.num_pts
        output = output.reshape(1, M * (num_pts * 2 * pose_width + 1))
        pred_plans_reshaped = output.reshape(-1, M, 2 * pose_width * num_pts + 1)
        path_conf = softmax(pred_plans_reshaped[0, :, -1])
        paths = pred_plans_reshaped[:, :, :-1].reshape(-1, 2, num_pts, pose_width)[:, 0, :, :2]
        best_path = paths[path_conf.argmax()]
        return dict(
            pred_logits=pred_plans_reshaped[0, :, -1],
            pred_confs=path_conf,
            pred_plans=paths,
            best_plan=best_path,
        )

    def __postprocess_detections(self, preds, nc=5, max_det=300):
        batch_size, anchors, _ = preds.shape  # i.e. shape (16, 8400, 84)
        boxes = preds[..., :4]
        scores = preds[..., 4 : 4 + nc]

        N = min(max_det, anchors)
        index = np.argsort(scores.max(axis=-1))[:, -N:]  # shape (B, N)

        # Gather boxes and scores
        batch_indices = np.arange(batch_size)[:, None]
        boxes = boxes[batch_indices, index]  # (B, N, 4)
        scores = scores[batch_indices, index]  # (B, N, nc)

        # Flatten and topk again
        flat_scores = scores.reshape(batch_size, -1)
        topk_indices = np.argsort(flat_scores, axis=1)[:, -N:]  # shape (B, N)
        topk_scores = np.take_along_axis(flat_scores, topk_indices, axis=1)

        # Compute box indices and class indices
        box_indices = topk_indices // nc
        class_indices = topk_indices % nc

        final_boxes = boxes[np.arange(batch_size)[:, None], box_indices]
        return np.concatenate(
            [final_boxes, topk_scores[..., None], class_indices[..., None].astype(np.float32)], axis=-1  # (B, N, 4)  # (B, N, 1)  # (B, N, 1)
        )
