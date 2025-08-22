import os
import time

from src.pipeline.fall_detect import FallDetector


def _fall_detect_config():

    _dir = os.path.dirname(os.path.abspath(__file__))
    _good_tflite_model = os.path.join(
        _dir,
        'ai_models/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite'
        )
    _good_edgetpu_model = os.path.join(
        _dir,
        'ai_models/posenet_mobilenet_v1_075_721_1281_quant_decoder_edgetpu.tflite'
        )
    _good_labels = 'ai_models/pose_labels.txt'
    config = {
        'model': {
            'tflite': _good_tflite_model,
            'edgetpu': _good_edgetpu_model,
            },
        'labels': _good_labels,
        'top_k': 3,
        'confidence_threshold': 0.6,
        'model_name':'mobilenet'
    }
    return config


def Fall_prediction(*args):
    config = _fall_detect_config()
    result = None
    fall_detector = FallDetector(**config)

    # If a single argument and it's a list of images (video case)
    if len(args) == 1 and isinstance(args[0], list) and len(args[0]) == 10:
        images = args[0]
        best_result = None
        best_score = -1
        # Process all consecutive pairs in the 10 frames
        for i in range(1, len(images)):
            def process_response(response):
                nonlocal result
                for res in response:
                    result = res['inference_result']
            process_response(fall_detector.process_sample(image=images[i-1]))
            time.sleep(fall_detector.min_time_between_frames)
            process_response(fall_detector.process_sample(image=images[i]))
            if result and len(result) == 1:
                category = result[0]['label']
                confidence = result[0]['confidence']
                angle = result[0]['leaning_angle']
                keypoint_corr = result[0]['keypoint_corr']
                if confidence > best_score:
                    best_score = confidence
                    best_result = {
                        "category": category,
                        "confidence": confidence,
                        "angle": angle,
                        "keypoint_corr": keypoint_corr
                    }
        return best_result if best_result else None

    # Fallback to old behavior for 2 or 3 images
    if len(args) == 2:
        img_1, img_2 = args
        def process_response(response):
            nonlocal result
            for res in response:
                result = res['inference_result']
        process_response(fall_detector.process_sample(image=img_1))
        time.sleep(fall_detector.min_time_between_frames)
        process_response(fall_detector.process_sample(image=img_2))
        if result and len(result) == 1:
            category = result[0]['label']
            confidence = result[0]['confidence']
            angle = result[0]['leaning_angle']
            keypoint_corr = result[0]['keypoint_corr']
            return {
                "category": category,
                "confidence": confidence,
                "angle": angle,
                "keypoint_corr": keypoint_corr
            }
        return None
    elif len(args) == 3:
        img_1, img_2, img_3 = args
        def process_response(response):
            nonlocal result
            for res in response:
                result = res['inference_result']
        process_response(fall_detector.process_sample(image=img_1))
        time.sleep(fall_detector.min_time_between_frames)
        process_response(fall_detector.process_sample(image=img_2))
        if result and len(result) == 1:
            category = result[0]['label']
            confidence = result[0]['confidence']
            angle = result[0]['leaning_angle']
            keypoint_corr = result[0]['keypoint_corr']
            return {
                "category": category,
                "confidence": confidence,
                "angle": angle,
                "keypoint_corr": keypoint_corr
            }
        time.sleep(fall_detector.min_time_between_frames)
        process_response(fall_detector.process_sample(image=img_3))
        if result and len(result) == 1:
            category = result[0]['label']
            confidence = result[0]['confidence']
            angle = result[0]['leaning_angle']
            keypoint_corr = result[0]['keypoint_corr']
            return {
                "category": category,
                "confidence": confidence,
                "angle": angle,
                "keypoint_corr": keypoint_corr
            }
        return None
    return None
