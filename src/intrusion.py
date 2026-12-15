
import cv2
import numpy as np


# ==========================================
# 1. RESTRICTED ZONE CONFIGURATION
# ==========================================

RESTRICTED_ZONE = np.array([
    (200, 150),
    (600, 150),
    (600, 479),
    (200, 479)
], dtype=np.int32)


# Store previous zone status of each tracked person
PERSON_ZONE_STATUS = {}

PENDING_ZONE_STATUS = {}

ZONE_CONFIRMATION_FRAMES = 8


# ==========================================
# 2. DRAW RESTRICTED ZONE
# ==========================================

def draw_restricted_zone(frame):

    cv2.polylines(
        frame,
        [RESTRICTED_ZONE],
        isClosed=True,
        color=(0, 0, 255),
        thickness=2
    )

    cv2.putText(
        frame,
        "RESTRICTED AREA",
        (200, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    return frame


# ==========================================
# 3. CHECK POINT INSIDE RESTRICTED ZONE
# ==========================================

def is_inside_restricted_zone(point):

    point = (int(point[0]), int(point[1]))

    result = cv2.pointPolygonTest(
        RESTRICTED_ZONE,
        point,
        False
    )

    return result >= 0


# ==========================================
# 4. DETECT ENTRY AND EXIT EVENTS
# ==========================================

def update_zone_status(track_id, inside_zone):

    # Initialize first observation
    if track_id not in PERSON_ZONE_STATUS:

        PERSON_ZONE_STATUS[track_id] = inside_zone
        return None

    previous_status = PERSON_ZONE_STATUS[track_id]

    # Person is still in the same zone
    if inside_zone == previous_status:

        PENDING_ZONE_STATUS.pop(track_id, None)
        return None

    # Check pending transition
    candidate, count = PENDING_ZONE_STATUS.get(
        track_id,
        (inside_zone, 0)
    )

    if candidate != inside_zone:
        candidate = inside_zone
        count = 1
    else:
        count += 1

    PENDING_ZONE_STATUS[track_id] = (candidate, count)

    # Wait for stable confirmation
    if count < ZONE_CONFIRMATION_FRAMES:
        return None

    # Confirm transition
    PERSON_ZONE_STATUS[track_id] = inside_zone

    PENDING_ZONE_STATUS.pop(track_id, None)

    if inside_zone:
        return "ENTRY"

    return "EXIT"
