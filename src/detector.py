"""
TRAFFIX AI: Advanced Computer Vision Detector & Spatial Association Engine.
Integrates YOLOv8 multi-class object detection, violator-plate spatial proximity matching,
plate readability scoring (Resolution, Sharpness, OCR Confidence, Detection Score),
and automated statutory citation data structuring.
"""

import time
import cv2
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from src.ocr_engine import extract_plate_text, parse_indian_plate

CLASS_COLORS = {
    'with helmet': (46, 204, 113),     # Emerald Green (BGR)
    'without helmet': (52, 73, 235),    # Vibrant Crimson Red (BGR)
    'rider': (241, 196, 15),            # Golden Yellow (BGR)
    'number plate': (255, 128, 0)       # Cyan/Blue (BGR)
}

CLASS_HEX = {
    'with helmet': '#2ecc71',
    'without helmet': '#e74c3c',
    'rider': '#f1c40f',
    'number plate': '#00a8ff'
}


def compute_plate_readability(crop_bgr: np.ndarray, det_conf: float, ocr_result: dict = None) -> tuple:
    """
    Compute a quantitative Readability Score (0 - 100%) for a number plate crop based on:
    1. Physical resolution / pixel area (characters need sufficient stroke pixels)
    2. Focus / sharpness (variance of Laplacian filter)
    3. Foreground/background contrast (pixel standard deviation)
    4. YOLO neural network detection confidence
    5. OCR validation score (presence of recognized alphanumeric characters / Indian RTO format)
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0, {"score": 0.0, "quality": "Unusable"}

    h, w = crop_bgr.shape[:2]
    area = w * h

    # 1. Resolution score: Target >= 8000 pixels (e.g. 160x50 px)
    s_res = min(1.0, area / 8000.0)

    # 2. Focus & sharpness via Laplacian variance
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    s_sharp = min(1.0, lap_var / 200.0)

    # 3. Contrast ratio
    contrast = float(np.std(gray))
    s_contrast = min(1.0, contrast / 45.0)

    # 4. OCR text readability
    s_ocr = 0.0
    if ocr_result:
        if ocr_result.get("is_valid_format"):
            s_ocr += 0.50
        raw_text = ocr_result.get("raw", "")
        if len(raw_text) >= 4 and not raw_text.startswith("NOT_") and "BLURRED" not in raw_text:
            s_ocr += 0.35
        if ocr_result.get("confidence") == "High":
            s_ocr += 0.15

    # 5. Composite weighted readability calculation
    composite = (0.30 * s_res) + (0.25 * s_sharp) + (0.25 * float(det_conf)) + (0.20 * s_ocr)
    score_pct = round(composite * 100.0, 1)

    if score_pct >= 70.0:
        quality = "High Readability"
    elif score_pct >= 45.0:
        quality = "Moderate Readability"
    else:
        quality = "Low Readability / Distant"

    metrics = {
        "score": score_pct,
        "quality": quality,
        "area": area,
        "dimensions": f"{w}x{h} px",
        "sharpness": round(lap_var, 1),
        "contrast": round(contrast, 1),
        "det_conf": round(det_conf * 100.0, 1)
    }

    return score_pct, metrics


class TrafficDetector:
    def __init__(self, model_path: str, easyocr_reader=None):
        self.model = YOLO(model_path)
        self.reader = easyocr_reader

    def associate_violator_with_plate(self, violator_box, plates):
        """
        Spatially associate an unhelmeted violator with the most plausible number plate,
        balancing vertical column alignment (dx) and plate readability score.
        High-readability foreground plates are strongly preferred over small, blurry background plates.
        """
        if not plates:
            return None

        vx1, vy1, vx2, vy2 = violator_box
        v_cx = (vx1 + vx2) / 2.0
        v_cy = (vy1 + vy2) / 2.0

        best_plate = None
        min_cost = float('inf')

        for pl in plates:
            px1, py1, px2, py2 = pl["box"]
            p_cx = (px1 + px2) / 2.0
            p_cy = (py1 + py2) / 2.0

            dy = p_cy - v_cy
            dx = abs(p_cx - v_cx)

            readability = pl.get("readability_score", 50.0) / 100.0

            # Plate must be below or near the rider's torso
            # Heavily penalize plates located above the head
            y_penalty = 0.0 if dy >= 0 else abs(dy) * 4.0

            # Cost formula: spatial offset divided by readability factor
            # Plates directly aligned (low dx) with high readability yield lowest cost
            spatial_distance = (dx * 1.5) + (max(0, dy) * 0.35) + y_penalty
            cost = spatial_distance / (readability + 0.15)

            if cost < min_cost:
                min_cost = cost
                best_plate = pl

        return best_plate

    def predict_image(
        self,
        image_bgr: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        augment: bool = False,
        fine_base: int = 1000,
    ):
        """
        Execute YOLOv8 detection (optionally with Test-Time Augmentation), crop extraction,
        readability scoring, OCR recognition, and spatial linking.
        Automatically selects and prioritizes the number plate with the highest readability.
        """
        t_start = time.time()
        h_orig, w_orig = image_bgr.shape[:2]

        t_inf_start = time.time()
        results = self.model.predict(
            image_bgr,
            conf=conf_thresh,
            iou=iou_thresh,
            augment=augment,
            verbose=False
        )[0]
        inference_time_ms = (time.time() - t_inf_start) * 1000

        boxes = results.boxes.xyxy.tolist() if results.boxes is not None else []
        confidences = results.boxes.conf.tolist() if results.boxes is not None else []
        cls_ids = results.boxes.cls.tolist() if results.boxes is not None else []

        detections = []
        for box, conf, cls_id in zip(boxes, confidences, cls_ids):
            label = self.model.names.get(int(cls_id), f"Class {int(cls_id)}")
            detections.append({
                "label": label,
                "confidence": float(conf),
                "box": [int(v) for v in box],
                "class_id": int(cls_id)
            })

        # Categorize detected objects
        helmets = [d for d in detections if d["label"] == 'with helmet']
        no_helmets = [d for d in detections if d["label"] == 'without helmet']
        riders = [d for d in detections if d["label"] == 'rider']
        plates = [d for d in detections if d["label"] == 'number plate']

        # Determine violation triggers
        is_violation = len(no_helmets) > 0
        is_triple_riding = len(riders) > 2

        evidence = {
            "violator_crops": [],
            "plate_crops": [],
            "plates_parsed": [],
            "highest_readability_plate": None
        }

        # 1. Process Number Plates, Readability Scoring & OCR
        t_ocr_start = time.time()
        processed_plates = []

        for i, pl in enumerate(plates):
            x1, y1, x2, y2 = pl["box"]
            pad_x = 10
            pad_y = 6
            crop_x1 = max(0, x1 - pad_x)
            crop_y1 = max(0, y1 - pad_y)
            crop_x2 = min(w_orig, x2 + pad_x)
            crop_y2 = min(h_orig, y2 + pad_y)
            plate_crop = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2]

            parsed_info = None
            if self.reader is not None and plate_crop.size > 0:
                parsed_info = extract_plate_text(self.reader, plate_crop)

            read_score, read_metrics = compute_plate_readability(
                plate_crop,
                det_conf=pl["confidence"],
                ocr_result=parsed_info
            )

            plate_entry = {
                "id": f"plate_{i+1}",
                "crop": plate_crop,
                "confidence": pl["confidence"],
                "box": [crop_x1, crop_y1, crop_x2, crop_y2],
                "orig_box": [x1, y1, x2, y2],
                "ocr": parsed_info,
                "readability_score": read_score,
                "readability_metrics": read_metrics,
                "is_highest_readability": False
            }
            pl["processed_entry"] = plate_entry
            pl["readability_score"] = read_score
            processed_plates.append(plate_entry)

        ocr_time_ms = (time.time() - t_ocr_start) * 1000

        # Sort all plates by Readability Score descending
        # Plate #1 is guaranteed to be the number plate with HIGHEST READABILITY
        processed_plates.sort(key=lambda x: x["readability_score"], reverse=True)

        if processed_plates:
            processed_plates[0]["is_highest_readability"] = True
            evidence["highest_readability_plate"] = processed_plates[0]

        evidence["plate_crops"] = processed_plates
        for p in processed_plates:
            if p.get("ocr") and p["ocr"].get("is_valid_format"):
                evidence["plates_parsed"].append(p["ocr"])

        # 2. Process Violators & Spatially Link to Corresponding Plate
        for i, nh in enumerate(no_helmets):
            x1, y1, x2, y2 = nh["box"]
            pad_x = int((x2 - x1) * 0.25)
            pad_y = int((y2 - y1) * 0.25)
            crop_x1 = max(0, x1 - pad_x)
            crop_y1 = max(0, y1 - pad_y)
            crop_x2 = min(w_orig, x2 + pad_x)
            crop_y2 = min(h_orig, y2 + pad_y)
            head_crop = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2]

            # Find matching plate for this specific violator
            associated_plate = self.associate_violator_with_plate(nh["box"], plates)
            assoc_entry = associated_plate.get("processed_entry") if associated_plate else None

            # If associated plate has very low readability or another plate has higher readability,
            # select the highest readability plate for the citation
            if evidence["highest_readability_plate"] is not None:
                if assoc_entry is None:
                    assoc_entry = evidence["highest_readability_plate"]
                elif evidence["highest_readability_plate"]["readability_score"] - assoc_entry["readability_score"] > 10.0:
                    assoc_entry = evidence["highest_readability_plate"]
                elif assoc_entry["readability_score"] < 50.0:
                    assoc_entry = evidence["highest_readability_plate"]

            evidence["violator_crops"].append({
                "id": f"violator_{i+1}",
                "crop": head_crop,
                "confidence": nh["confidence"],
                "box": [crop_x1, crop_y1, crop_x2, crop_y2],
                "associated_plate": assoc_entry
            })

        # 3. Formulate Formal Statutory Challan Records
        challan_records = []
        if is_violation:
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            for idx, viol in enumerate(evidence["violator_crops"]):
                assoc = viol.get("associated_plate")
                parsed = assoc.get("ocr") if assoc else None

                # Prioritize valid Indian RTO formatted candidate across all detected plates
                if not parsed or not parsed.get("is_valid_format"):
                    valid_alternatives = [p for p in evidence["plates_parsed"] if p.get("is_valid_format")]
                    if valid_alternatives:
                        parsed = valid_alternatives[0]
                    elif evidence["highest_readability_plate"] and evidence["highest_readability_plate"].get("ocr"):
                        parsed = evidence["highest_readability_plate"]["ocr"]

                if parsed:
                    plate_info = parsed
                else:
                    plate_info = {
                        "raw": "NOT_DETECTED",
                        "formatted": "PLATE OBSCURED / PENDING MANUAL VERIFICATION",
                        "state_name": "Regional Transport Office (Pending Review)",
                        "state_code": "IN",
                        "is_valid_format": False,
                        "confidence": "Manual Review"
                    }

                challan_id = f"CH-{datetime.now().strftime('%Y%m%d%H%M%S')}-{idx+1:02d}{np.random.randint(10, 99)}"

                challan_records.append({
                    "challan_id": challan_id,
                    "violator_index": idx + 1,
                    "timestamp": now_str,
                    "vehicle_number": plate_info.get("formatted"),
                    "raw_plate": plate_info.get("raw"),
                    "state_jurisdiction": plate_info.get("state_name"),
                    "head_crop": viol["crop"],
                    "plate_crop": assoc["crop"] if assoc else (evidence["plate_crops"][0]["crop"] if evidence["plate_crops"] else None),
                    "readability_score": assoc.get("readability_score") if assoc else (evidence["highest_readability_plate"]["readability_score"] if evidence["highest_readability_plate"] else 0.0),
                    "readability_metrics": assoc.get("readability_metrics") if assoc else (evidence["highest_readability_plate"]["readability_metrics"] if evidence["highest_readability_plate"] else {}),
                    "violations": [
                        {
                            "code": "MV_SEC_129_194D",
                            "title": "Riding Two-Wheeler Without Protective Headgear (Helmet)",
                            "statute": "Section 129 read with Section 194D, The Motor Vehicles (Amendment) Act 2019",
                            "penalty_amount": int(fine_base),
                            "license_action": "Mandatory 3 Months Driving License Suspension Recommendation"
                        }
                    ] + ([{
                        "code": "MV_SEC_128_194C",
                        "title": "Overcrowded / Triple Riding on Motorcycle",
                        "statute": "Section 128 read with Section 194C, MV Act 2019",
                        "penalty_amount": 1000,
                        "license_action": "Additional Statutory Penalty Compounded"
                    }] if is_triple_riding else []),
                    "total_fine": int(fine_base) + (1000 if is_triple_riding else 0),
                    "violator_count": len(no_helmets),
                    "status": "CHALLAN_ISSUED",
                    "payment_status": "UNPAID"
                })

        # Draw visually engaging annotations
        annotated_bgr = self.draw_annotations(image_bgr, detections, evidence)
        total_time_ms = (time.time() - t_start) * 1000

        return {
            "detections": detections,
            "counts": {
                "with_helmet": len(helmets),
                "without_helmet": len(no_helmets),
                "rider": len(riders),
                "number_plate": len(plates),
                "total": len(detections)
            },
            "is_violation": is_violation,
            "is_triple_riding": is_triple_riding,
            "evidence": evidence,
            "challan_records": challan_records,
            "annotated_bgr": annotated_bgr,
            "latency": {
                "inference_ms": round(inference_time_ms, 2),
                "ocr_ms": round(ocr_time_ms, 2),
                "total_ms": round(total_time_ms, 2),
                "fps": round(1000.0 / max(total_time_ms, 1), 1)
            }
        }

    def draw_annotations(self, image_bgr: np.ndarray, detections: list, evidence: dict = None) -> np.ndarray:
        """
        Draw crisp bounding boxes, high-visibility badges, and labels.
        Highlights the selected number plate with highest readability.
        """
        canvas = image_bgr.copy()
        highest_plate_box = None
        highest_score = None
        if evidence and evidence.get("highest_readability_plate"):
            highest_plate = evidence["highest_readability_plate"]
            highest_plate_box = highest_plate.get("orig_box") or highest_plate.get("box")
            highest_score = highest_plate.get("readability_score", 0.0)

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            label = det["label"]
            conf = det["confidence"]
            color = CLASS_COLORS.get(label, (255, 255, 255))

            # If this is the plate with highest readability, highlight with golden cyan border
            is_highest = False
            if label == 'number plate' and highest_plate_box:
                if det["box"] == highest_plate_box or (abs(x1 - highest_plate_box[0]) <= 15 and abs(y1 - highest_plate_box[1]) <= 15):
                    is_highest = True

            thickness = 3 if (label == 'without helmet' or is_highest) else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 215, 255) if is_highest else color, thickness)

            # Header pill: highlight with explicit highest readability label
            if is_highest:
                tag_text = f"★ HIGHEST READABILITY {highest_score:.0f}%" if highest_score else f"★ HIGHEST READABILITY {int(conf*100)}%"
            else:
                tag_text = f"{label.upper()} {int(conf*100)}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.52
            font_thick = 1
            (text_w, text_h), baseline = cv2.getTextSize(tag_text, font, font_scale, font_thick)

            badge_bg = (0, 215, 255) if is_highest else color
            cv2.rectangle(
                canvas,
                (x1, max(0, y1 - text_h - 10)),
                (x1 + text_w + 10, max(0, y1)),
                badge_bg,
                -1
            )
            text_color = (0, 0, 0) if (is_highest or label in ['rider', 'with helmet']) else (255, 255, 255)
            cv2.putText(
                canvas,
                tag_text,
                (x1 + 5, max(0, y1 - 4)),
                font,
                font_scale,
                text_color,
                font_thick,
                cv2.LINE_AA
            )

        return canvas
