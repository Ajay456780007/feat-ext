import cv2
from retinaface import RetinaFace


def extract_face_roi_retinaface(image_path, margin=20, resize_dim=(224, 224), save_path=None):
    """
    Extracts the face ROI from an image using RetinaFace.
    If no face is detected, it crops 20 pixels from each side and resizes the image.

    Args:
        image_path (str): Path to input image.
        margin (int): Extra padding around detected face.
        resize_dim (tuple): Output size if resizing is needed.
        save_path (str, optional): Path to save cropped face.

    Returns:
        np.ndarray: Cropped/resized face ROI image.
    """
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Image not found: {image_path}")
    h, w, _ = image.shape

    # Try detecting face using RetinaFace
    detections = RetinaFace.detect_faces(image_path)

    if isinstance(detections, dict) and len(detections) > 0:
        # Take the first detected face
        first_key = list(detections.keys())[0]
        x1, y1, x2, y2 = detections[first_key]['facial_area']

        # Add margin and clip boundaries
        x1, y1 = max(0, x1 - margin), max(0, y1 - margin)
        x2, y2 = min(w, x2 + margin), min(h, y2 + margin)

        # Crop face region
        face_roi = image[y1:y2, x1:x2]

        # Resize to standard dimension
        face_roi = cv2.resize(face_roi, resize_dim)

    else:
        # Fallback: simple crop (20px from all sides)
        print(f"No face detected in {image_path}, applying fallback crop.")
        x1, y1 = 20, 20
        x2, y2 = w - 20, h - 20

        # Ensure image is large enough
        if x2 - x1 < 50 or y2 - y1 < 50:
            face_roi = image  # skip crop if image is too small
        else:
            face_roi = image[y1:y2, x1:x2]

        # Resize
        face_roi = cv2.resize(face_roi, resize_dim)

    # Optionally save
    if save_path:
        cv2.imwrite(save_path, face_roi)

    return face_roi

roi = extract_face_roi_retinaface(
    "../Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset/baijingting/0_0_9.jpg",
    margin=1,
    resize_dim=(224, 224),
    save_path="cropped_face.jpg"
)

cv2.imshow("Extracted ROI", roi)
cv2.waitKey(0)
cv2.destroyAllWindows()
