from pathlib import Path

import cv2
import numpy as np
import streamlit as st


def order_points(points):
    rect = np.zeros((4, 2), dtype="float32")
    sums = points.sum(axis=1)
    rect[0] = points[np.argmin(sums)]
    rect[2] = points[np.argmax(sums)]

    differences = np.diff(points, axis=1)
    rect[1] = points[np.argmin(differences)]
    rect[3] = points[np.argmax(differences)]
    return rect


def four_point_transform(image, points):
    rect = order_points(points)
    top_left, top_right, bottom_right, bottom_left = rect

    width = max(
        int(np.linalg.norm(bottom_right - bottom_left)),
        int(np.linalg.norm(top_right - top_left)),
    )
    height = max(
        int(np.linalg.norm(top_right - bottom_right)),
        int(np.linalg.norm(top_left - bottom_left)),
    )
    if width < 1 or height < 1:
        return None

    destination = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype="float32",
    )
    transform = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, transform, (width, height))


def scan_document(image, mode):
    ratio = image.shape[0] / 500.0
    resized = cv2.resize(image, (max(1, int(image.shape[1] / ratio)), 500))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 75, 200)

    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(
        dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    image_area = resized.shape[0] * resized.shape[1]
    document = None
    for contour in contours[:15]:
        area = cv2.contourArea(contour)
        if area < 0.10 * image_area or area > 0.95 * image_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approximation) == 4:
            document = approximation
            break

    if document is None:
        return None

    warped = four_point_transform(image, document.reshape(4, 2) * ratio)
    if warped is None or mode == "Color":
        return warped

    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        warped_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15,
        10,
    )


st.set_page_config(page_title="Document Scanner", page_icon="📄")
st.title("Document Scanner")
st.write("Upload a photo of a document to straighten and scan it.")

uploaded_file = st.file_uploader(
    "Choose an image", type=["png", "jpg", "jpeg", "webp"]
)
mode = st.radio("Result style", ["Black & white", "Color"], horizontal=True)

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        st.error("This image could not be opened. Try a different image file.")
    else:
        with st.spinner("Scanning document..."):
            result = scan_document(
                image, "Color" if mode == "Color" else "Black & white"
            )

        if result is None:
            st.warning(
                "Could not detect the document edges. Try a clearer photo with "
                "the whole page visible against a contrasting background."
            )
        else:
            original_column, result_column = st.columns(2)
            with original_column:
                st.subheader("Original")
                st.image(image_bytes, use_container_width=True)
            with result_column:
                st.subheader("Scanned result")
                st.image(
                    result,
                    channels="BGR" if result.ndim == 3 else "GRAY",
                    use_container_width=True,
                )

            extension = Path(uploaded_file.name).stem or "document"
            success, encoded_result = cv2.imencode(".png", result)
            if not success:
                st.error("Could not prepare the scanned image for download.")
            else:
                st.download_button(
                    "Download scanned image",
                    data=encoded_result.tobytes(),
                    file_name=f"{extension}_scanned.png",
                    mime="image/png",
                )
