"""
TRAFFIX AI: Advanced License Plate OCR Preprocessing and Indian RTO Parsing Engine.
Specialized for Indian vehicle registration plates (HSRP and standard plates).
Features:
- Individual and multi-line 2D spatial candidate extraction
- Low-confidence noise suppression (ignores frame screws, brackets and artifacts)
- Prefix windowing to strip trailing/leading OCR noise
- Position-aware Indian registration character repairs (e.g. 'TNG940032' -> 'TN-69-A-0032')
- Complete 36 State/UT RTO mapping + Bharat Series (BH)
"""

import cv2
import re
import numpy as np

# Official Indian States & Union Territories
INDIAN_RTO_CODES = {
    'AN': 'Andaman and Nicobar Islands',
    'AP': 'Andhra Pradesh',
    'AR': 'Arunachal Pradesh',
    'AS': 'Assam',
    'BR': 'Bihar',
    'CG': 'Chhattisgarh',
    'CH': 'Chandigarh',
    'DD': 'Daman and Diu',
    'DL': 'Delhi NCT',
    'DN': 'Dadra and Nagar Haveli',
    'GA': 'Goa',
    'GJ': 'Gujarat',
    'HP': 'Himachal Pradesh',
    'HR': 'Haryana',
    'JH': 'Jharkhand',
    'JK': 'Jammu and Kashmir',
    'KA': 'Karnataka',
    'KL': 'Kerala',
    'LA': 'Ladakh',
    'LD': 'Lakshadweep',
    'MH': 'Maharashtra',
    'ML': 'Meghalaya',
    'MN': 'Manipur',
    'MP': 'Madhya Pradesh',
    'MZ': 'Mizoram',
    'NL': 'Nagaland',
    'OD': 'Odisha',
    'OR': 'Odisha',
    'PB': 'Punjab',
    'PY': 'Puducherry',
    'RJ': 'Rajasthan',
    'SK': 'Sikkim',
    'TN': 'Tamil Nadu',
    'TR': 'Tripura',
    'TS': 'Telangana',
    'UA': 'Uttarakhand',
    'UK': 'Uttarakhand',
    'UP': 'Uttar Pradesh',
    'WB': 'West Bengal',
    'BH': 'Bharat Series (All-India)'
}

# State prefix optical confusion corrections
STATE_CORRECTIONS = {
    '9L': 'DL', 'OL': 'DL', 'QL': 'DL', '1L': 'DL', 'IL': 'DL', 'PL': 'DL', '0L': 'DL', 'DL': 'DL',
    'TM': 'TN', 'TY': 'TN', 'TI': 'TN', 'TTN': 'TN', 'TN': 'TN',
    'KE': 'KL', 'KI': 'KL', 'K1': 'KL', 'KLO': 'KL0', 'KL': 'KL',
    'HA': 'HR', 'HB': 'HR', 'H8': 'HR', 'HR': 'HR',
    'MB': 'MH', 'MR': 'MH', 'MI': 'MH', 'MH': 'MH',
    'UI': 'UP', 'UF': 'UP', 'UP': 'UP',
    'KA': 'KA', 'GA': 'GA', 'GJ': 'GJ', 'RJ': 'RJ', 'PB': 'PB',
    'WB': 'WB', 'CH': 'CH', 'TS': 'TS', 'AP': 'AP', 'MP': 'MP', 'BR': 'BR'
}

# Vehicle manufacturer branding printed on mudguards / fenders / plate frames
INDIAN_BRANDS = {
    'YAMAHA', 'YAHAHA', 'YAKAHA', 'YAMAYA', 'YAUAHA', 'YAVAVA', 'IAVAHA', 'VIMAHA', 'YAMAMA', 'MAMNM', 'YAMA',
    'BAJAJ', 'HONDA', 'TVS', 'SUZUKI',
    'HERO', 'KTM', 'ROYALENFIELD', 'ROYAL', 'ENFIELD',
    'KAWASAKI', 'VESPA', 'APRILIA', 'JAWA', 'HARLEY', 'INDIA', 'IND'
}

LETTER_TO_DIGIT = {
    'O': '0', 'D': '0', 'Q': '0',
    'I': '1', 'L': '1', 'T': '1',
    'Z': '2',
    'S': '5',
    'G': '6', 'C': '0',
    'B': '8',
    'A': '4'
}

DIGIT_TO_LETTER = {
    '0': 'O',
    '1': 'I',
    '2': 'Z',
    '5': 'S',
    '8': 'B',
    '6': 'G',
    '4': 'A'
}


def clean_plate_text(raw_text: str) -> str:
    """Strip noise, whitespace, non-alphanumeric symbols, and vehicle brand names."""
    if not raw_text:
        return ""
    text = raw_text.upper().strip()
    for brand in INDIAN_BRANDS:
        text = text.replace(brand, '')
    cleaned = re.sub(r'[^A-Z0-9]', '', text)
    return cleaned


def parse_indian_plate(text: str):
    """
    Statutory Indian vehicle registration parser with position-aware character repair.
    Validates against:
    - Standard 10/9-char: SS-NN-XX-NNNN (e.g. TN-69-A-0032, DL-01-AB-1234)
    - Legacy 8/7-char: SS-NN-NNNN (e.g. KL-07-4811)
    - Short / Multi-line: SS-XX-NNNN (e.g. DL-HL-6107)
    - Bharat Series: NN-BH-NNNN-XX (e.g. 22 BH 1234 AA)
    """
    t = clean_plate_text(text)
    if not t or len(t) < 4:
        return None

    # Check Bharat (BH) series: 2 digits + 'BH' + 4 digits + 1-2 letters
    m_bh = re.match(r'^(\d{2})BH(\d{4})([A-Z]{1,2})$', t)
    if m_bh:
        yr, num, ser = m_bh.groups()
        return {
            "raw": text,
            "repaired": t,
            "formatted": f"{yr} BH {num} {ser}",
            "state_code": "BH",
            "state_name": "Bharat Series (All-India Registration)",
            "district_code": "00",
            "series": ser,
            "number": num,
            "confidence": "High",
            "is_valid_format": True
        }

    # Extract state prefix
    st = t[:2]
    st = STATE_CORRECTIONS.get(st, st)

    # Check 3-char prefix like 'KLO' -> 'KL0'
    if st not in INDIAN_RTO_CODES:
        if t[:3] == 'KLO':
            st = 'KL'
            t = 'KL0' + t[3:]
        elif t[:3] == 'TTN':
            st = 'TN'
            t = 'TN' + t[3:]
        elif t[:3] in ['9LH', 'OLH']:
            st = 'DL'
            t = 'DL' + t[2:]
        else:
            return None

    if st not in INDIAN_RTO_CODES:
        return None

    state_name = INDIAN_RTO_CODES[st]
    rem = t[2:]
    if len(rem) < 3:
        return None

    # Try position-aware character reconstruction:
    # 1. Standard: District (1-2 digits), Series (0-3 letters), Number (3-4 digits)
    if 6 <= len(rem) <= 9:
        d_raw = rem[:2]
        d_fixed = ''.join([LETTER_TO_DIGIT.get(c, c) for c in d_raw])

        num_len = 4 if len(rem) >= 6 else 3
        n_raw = rem[-num_len:]
        n_fixed = ''.join([LETTER_TO_DIGIT.get(c, c) for c in n_raw])

        s_raw = rem[2:-num_len]
        s_fixed = ''.join([DIGIT_TO_LETTER.get(c, c) for c in s_raw])
        if s_fixed in ['1K', 'IK', 'UK']:
            s_fixed = 'JK'
        # Repair edge noise artifacts on 3-letter series (e.g. 'JWV' -> 'JW')
        if len(s_fixed) == 3 and s_fixed[-1] in ['V', 'I', 'L', 'T', '1']:
            s_fixed = s_fixed[:2]

        if d_fixed.isdigit() and n_fixed.isdigit() and (not s_fixed or s_fixed.isalpha()):
            ser_part = f"-{s_fixed}" if s_fixed else ""
            return {
                "raw": text,
                "repaired": f"{st}{d_fixed}{s_fixed}{n_fixed}",
                "formatted": f"{st}-{d_fixed.zfill(2)}{ser_part}-{n_fixed.zfill(4)}",
                "state_code": st,
                "state_name": state_name,
                "district_code": d_fixed.zfill(2),
                "series": s_fixed if s_fixed else "--",
                "number": n_fixed.zfill(4),
                "confidence": "High",
                "is_valid_format": True
            }

    # 2. Legacy / Short without series: District (1-2 digits) + Number (3-4 digits)
    if len(rem) in [5, 6]:
        d_fixed = ''.join([LETTER_TO_DIGIT.get(c, c) for c in rem[:2]])
        n_fixed = ''.join([LETTER_TO_DIGIT.get(c, c) for c in rem[2:]])
        if d_fixed.isdigit() and n_fixed.isdigit():
            return {
                "raw": text,
                "repaired": f"{st}{d_fixed}{n_fixed}",
                "formatted": f"{st}-{d_fixed.zfill(2)}-{n_fixed.zfill(4)}",
                "state_code": st,
                "state_name": state_name,
                "district_code": d_fixed.zfill(2),
                "series": "--",
                "number": n_fixed.zfill(4),
                "confidence": "Medium",
                "is_valid_format": True
            }

    # 3. Two-wheeler stacked format without explicit district: State (2 letters) + Series (1-2 letters) + Number (3-4 digits)
    # e.g., DL-HL-6107
    if 5 <= len(rem) <= 7:
        num_len = 4 if len(rem) >= 5 else 3
        n_raw = rem[-num_len:]
        n_fixed = ''.join([LETTER_TO_DIGIT.get(c, c) for c in n_raw])
        s_raw = rem[:-num_len]
        s_fixed = ''.join([DIGIT_TO_LETTER.get(c, c) for c in s_raw])
        if n_fixed.isdigit() and s_fixed.isalpha():
            return {
                "raw": text,
                "repaired": f"{st}{s_fixed}{n_fixed}",
                "formatted": f"{st}-{s_fixed}-{n_fixed.zfill(4)}",
                "state_code": st,
                "state_name": state_name,
                "district_code": "01",
                "series": s_fixed,
                "number": n_fixed.zfill(4),
                "confidence": "Medium",
                "is_valid_format": True
            }

    return None


def estimate_plate_skew_angle(crop_bgr):
    """
    Estimate dominant license plate rotation angle using Canny edge detection
    and probabilistic Hough line transform.
    Returns angle in degrees (negative for clockwise slant, positive for counter-clockwise).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=15, maxLineGap=5)
    
    if lines is None:
        return 0.0

    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx = x2 - x1
        dy = y2 - y1
        if dx != 0:
            ang = np.degrees(np.arctan2(dy, dx))
            # Normalize to [-45, 45]
            while ang > 45: ang -= 90
            while ang < -45: ang += 90
            if abs(ang) > 2.0:
                angles.append(ang)

    if not angles:
        return 0.0

    # Cluster into 5-degree bins between -45 and 45
    counts, bin_edges = np.histogram(angles, bins=18, range=(-45, 45))
    max_bin = int(np.argmax(counts))
    if counts[max_bin] < 3:
        return 0.0

    peak_angles = [a for a in angles if bin_edges[max_bin] <= a < bin_edges[max_bin + 1]]
    if not peak_angles:
        return 0.0

    return float(np.median(peak_angles))


def rotate_crop(img, angle):
    """Rotate image around its center by angle degrees using bicubic interpolation."""
    if abs(angle) < 0.5:
        return img
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess_plate_variations(crop_bgr):
    """
    Generate high-fidelity, contrast-enhanced, and deskewed image representations for EasyOCR.
    Avoids destructive 1-bit binarization that creates noise artifacts.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return []

    h, w = crop_bgr.shape[:2]
    scale = max(2.5, 180.0 / max(h, 1))

    # Check for plate skew / tilt
    skew = estimate_plate_skew_angle(crop_bgr)
    variations = []

    if abs(skew) >= 3.0:
        # Prioritize deskewed variants: round(skew), round(skew) - 1.0, round(skew) + 1.0, and raw skew
        deskew_angles = [round(skew), round(skew) - 1.0, round(skew) + 1.0, skew]
        seen = set()
        deskew_angles = [a for a in deskew_angles if not (round(a, 1) in seen or seen.add(round(a, 1)))]

        for ang in deskew_angles:
            rot = rotate_crop(crop_bgr, ang)
            rot_lg = cv2.resize(rot, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            variations.append(rot_lg)
            
            # Bilateral filter
            cb = cv2.bilateralFilter(rot_lg, 9, 75, 75)
            variations.append(cb)

            # CLAHE
            gray_rot = cv2.cvtColor(rot_lg, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray_rot)
            variations.append(clahe)

    # Standard unrotated variations
    resized = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    color_bilateral = cv2.bilateralFilter(resized, 9, 75, 75)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    gaussian = cv2.GaussianBlur(gray_bilateral, (0, 0), 2.0)
    unsharp = cv2.addWeighted(gray_bilateral, 1.5, gaussian, -0.5, 0)
    clahe_unrot = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)

    variations.extend([resized, color_bilateral, clahe_unrot, unsharp])
    return variations


def assemble_multiline_boxes(raw_detections, img_h):
    """
    Group detected text fragments into vertical lines (Top Row vs Bottom Row).
    Uses adaptive character-height thresholding to keep distinct plate rows separate.
    """
    if not raw_detections:
        return []

    items = []
    for box, text, conf in raw_detections:
        if conf < 0.08 or len(text.strip()) == 0:
            continue
        clean_t = clean_plate_text(text)
        if not clean_t:
            continue
        cy = np.mean([p[1] for p in box])
        cx = np.mean([p[0] for p in box])
        bh = max([p[1] for p in box]) - min([p[1] for p in box])
        items.append({
            'text': clean_t,
            'raw': text,
            'cx': cx,
            'cy': cy,
            'bh': bh,
            'conf': float(conf)
        })

    if not items:
        return []

    # Sort vertically
    items = sorted(items, key=lambda x: x['cy'])

    # Adaptive vertical clustering: character-height based threshold
    median_h = np.median([it['bh'] for it in items])
    line_threshold = min(median_h * 0.7, img_h * 0.18)

    lines = []
    curr_line = [items[0]]
    curr_line_anchor = items[0]['cy']

    for it in items[1:]:
        if abs(it['cy'] - curr_line_anchor) < line_threshold:
            curr_line.append(it)
        else:
            lines.append(curr_line)
            curr_line = [it]
            curr_line_anchor = it['cy']
    lines.append(curr_line)

    # Sort each line left-to-right
    assembled_tokens = []
    total_conf = []
    for line in lines:
        line_sorted = sorted(line, key=lambda x: x['cx'])
        line_str = ''.join([x['text'] for x in line_sorted])
        assembled_tokens.append(line_str)
        total_conf.extend([x['conf'] for x in line_sorted])

    avg_conf = float(np.mean(total_conf)) if total_conf else 0.0
    combined_string = ''.join(assembled_tokens)

    return [(combined_string, assembled_tokens, avg_conf)]


def extract_plate_text(reader, crop_bgr):
    """
    Run EasyOCR with multi-line 2D spatial clustering and strict statutory validation.
    Returns parsed Indian plate info or a clean, professional fallback (no gibberish).
    """
    if reader is None or crop_bgr is None or crop_bgr.size == 0:
        return None

    versions = preprocess_plate_variations(crop_bgr)
    candidates = []

    for img_ver in versions:
        try:
            results = reader.readtext(img_ver, paragraph=False)
            if not results:
                continue

            # 1. Test EVERY individual box detection first (highest fidelity)
            for box, text, conf in results:
                c_text = clean_plate_text(text)
                if len(c_text) >= 4:
                    candidates.append((c_text, float(conf)))

            # 2. Multi-line clustered string (filtering noise boxes)
            clustered = assemble_multiline_boxes(results, img_ver.shape[0])
            for comb_str, tokens, conf in clustered:
                c_comb = clean_plate_text(comb_str)
                if len(c_comb) >= 4:
                    candidates.append((c_comb, float(conf)))

            # 3. Horizontal flat string
            sorted_res = sorted(results, key=lambda x: x[0][0][0])
            flat_text = clean_plate_text(''.join([r[1] for r in sorted_res if r[2] >= 0.08]))
            if len(flat_text) >= 4:
                candidates.append((flat_text, float(np.mean([r[2] for r in sorted_res]))))

        except Exception:
            continue

    if not candidates:
        return {
            "raw": "NOT_DETECTED",
            "repaired": "NOT_DETECTED",
            "formatted": "PLATE NOT LEGIBLE (OFFICER VERIFICATION REQUIRED)",
            "state_code": "--",
            "state_name": "Pending Officer Verification",
            "district_code": "--",
            "series": "--",
            "number": "--",
            "confidence": "Low",
            "is_valid_format": False
        }

    # Evaluate all candidates + prefix substring windows
    best_candidate = None
    best_score = -1.0

    for text, conf in candidates:
        # Check text itself and prefixes if length > 8 (to strip trailing noise)
        test_strings = [text]
        if len(text) > 8:
            for l in [10, 9, 8, 7]:
                if l < len(text):
                    test_strings.append(text[:l])

        for cand_str in test_strings:
            parsed = parse_indian_plate(cand_str)
            if parsed and parsed.get("is_valid_format"):
                # Prioritize High confidence + statutory series presence + complete matches
                score = conf + (3.0 if parsed.get("confidence") == "High" else 1.0)
                if parsed.get("series") != "--":
                    score += 1.0
                if len(cand_str) == len(text):
                    score += 0.5
                if score > best_score:
                    best_score = score
                    best_candidate = parsed

    if best_candidate is not None:
        return best_candidate

    # Fallback pass: targeted motorcycle tilt angles if still unreadable
    fallback_angles = [-26.0, -20.0, 20.0, 26.0]
    h, w = crop_bgr.shape[:2]
    scale = max(2.5, 180.0 / max(h, 1))
    clahe_engine = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    for ang in fallback_angles:
        try:
            rot = rotate_crop(crop_bgr, ang)
            rot_lg = cv2.resize(rot, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            gray_rot = cv2.cvtColor(rot_lg, cv2.COLOR_BGR2GRAY)
            clahe_rot = clahe_engine.apply(gray_rot)
            
            for test_img in [rot_lg, clahe_rot]:
                fb_res = reader.readtext(test_img, paragraph=False)
                for box, text, conf in fb_res:
                    c_text = clean_plate_text(text)
                    if len(c_text) >= 4:
                        parsed = parse_indian_plate(c_text)
                        if parsed and parsed.get("is_valid_format"):
                            return parsed
        except Exception:
            continue

    # Clean fallback: Return honest manual review status, never noisy gibberish!
    best_raw = max([c[0] for c in candidates if len(c[0]) >= 3], key=len, default="UNREADABLE")
    return {
        "raw": best_raw,
        "repaired": best_raw,
        "formatted": "PLATE BLURRED / MANUAL VERIFICATION REQUIRED",
        "state_code": "--",
        "state_name": "Regional Transport Office (RTO) - Pending Review",
        "district_code": "--",
        "series": "--",
        "number": best_raw,
        "confidence": "Low",
        "is_valid_format": False
    }
