import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(layout="wide")
st.title("Embroidery Area Pricing Calculator")

# ---------------- Currency Settings ----------------

st.sidebar.header("Currency Settings")

currency_mode = st.sidebar.radio(
    "Select Pricing Currency",
    ["INR", "USD"],
    index=0
)

exchange_rate = 1.0

if currency_mode == "USD":
    exchange_rate = st.sidebar.number_input(
        "USD → INR Exchange Rate",
        min_value=1.0,
        value=83.0,
        step=0.1
    )

# ---------------- Fabric Dimensions ----------------

st.sidebar.header("Fabric Dimensions")

real_width_m = st.sidebar.number_input(
    "Fabric Width (meters)", value=1.0, min_value=0.01
)

real_height_m = st.sidebar.number_input(
    "Fabric Height (meters)", value=0.6, min_value=0.01
)

# ---------------- Pricing ----------------

st.sidebar.header("Pricing (per m²)")

default_embroidery = 10.0 if currency_mode == "USD" else 600.0
default_base = 5.0 if currency_mode == "USD" else 300.0

embroidery_price_input = st.sidebar.number_input(
    "Embroidery Price",
    value=default_embroidery
)

base_price_input = st.sidebar.number_input(
    "Base Fabric Price",
    value=default_base
)

# Convert everything internally to INR
if currency_mode == "USD":
    embroidery_price = embroidery_price_input * exchange_rate
    base_price = base_price_input * exchange_rate
else:
    embroidery_price = embroidery_price_input
    base_price = base_price_input

# ---------------- Detection Sensitivity ----------------

st.sidebar.header("Detection Sensitivity")

distance_threshold = st.sidebar.slider(
    "Distance From White", 0, 60, 20
)

chroma_threshold = st.sidebar.slider(
    "Color Strength (Chroma)", 0, 60, 15
)

uploaded_file = st.file_uploader(
    "Upload Fabric Image", type=["jpg", "jpeg", "png"]
)

# ---------------- Processing ----------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image = np.array(image)

    st.subheader("Original Image")
    st.image(image, use_column_width=True)

    # -------- Fabric Mask (Background Removal) --------

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, fabric_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((5,5), np.uint8)
    fabric_mask = cv2.morphologyEx(fabric_mask, cv2.MORPH_CLOSE, kernel)
    fabric_mask = cv2.morphologyEx(fabric_mask, cv2.MORPH_OPEN, kernel)

    # Shrink to remove edge borders
    shrink_kernel = np.ones((15,15), np.uint8)
    fabric_mask = cv2.erode(fabric_mask, shrink_kernel)

    st.subheader("Fabric Mask")
    st.image(fabric_mask, use_column_width=True)

    # -------- Lighting Correction --------

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)

    L_blur = cv2.GaussianBlur(L, (21,21), 0)
    L_corrected = cv2.divide(L, L_blur, scale=255)

    lab_corrected = cv2.merge([L_corrected, A, B])
    image_corrected = cv2.cvtColor(lab_corrected, cv2.COLOR_LAB2RGB)

    st.subheader("Lighting Corrected")
    st.image(image_corrected, use_column_width=True)

    # -------- Embroidery Detection --------

    lab_corr = cv2.cvtColor(image_corrected, cv2.COLOR_RGB2LAB)
    L2, A2, B2 = cv2.split(lab_corr)

    chroma = np.sqrt((A2 - 128)**2 + (B2 - 128)**2)

    img_float = image_corrected.astype(np.float32)
    white = np.array([255,255,255], dtype=np.float32)
    distance_from_white = np.linalg.norm(img_float - white, axis=2)

    mask = (
        (
            (distance_from_white > distance_threshold) |
            (chroma > chroma_threshold)
        )
        &
        (fabric_mask == 255)
    ).astype(np.uint8)

    kernel_small = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_small)

    st.subheader("Embroidery Mask")
    st.image(mask * 255, use_column_width=True)

    # -------- Overlay --------

    overlay = image.copy()
    overlay[mask == 1] = [255, 0, 0]

    st.subheader("Overlay Preview")
    st.image(overlay, use_column_width=True)

    # -------- Area Calculation --------

    img_height_px, img_width_px = image.shape[:2]

    total_pixels = np.sum(fabric_mask == 255)
    embroidery_pixels = np.sum(mask)

    percentage = (embroidery_pixels / total_pixels) * 100 if total_pixels > 0 else 0

    meters_per_pixel_x = real_width_m / img_width_px
    meters_per_pixel_y = real_height_m / img_height_px
    area_per_pixel = meters_per_pixel_x * meters_per_pixel_y

    embroidery_area = embroidery_pixels * area_per_pixel
    total_area = total_pixels * area_per_pixel
    base_area = total_area - embroidery_area

    embroidery_cost = embroidery_area * embroidery_price
    base_cost = base_area * base_price
    final_price = embroidery_cost + base_cost

    # -------- Proper Pricing Tally --------

    st.markdown("---")
    st.subheader("Fabric & Area Summary")

    st.write(f"Total Fabric Area: **{total_area:.4f} m²**")
    st.write(f"Embroidery Area: **{embroidery_area:.4f} m²**")
    st.write(f"Base Fabric Area: **{base_area:.4f} m²**")
    st.write(f"Embroidery Coverage: **{percentage:.2f}%**")

    st.markdown("---")
    st.subheader("Cost Breakdown (INR)")

    st.write(f"Embroidery Cost: ₹{embroidery_cost:,.2f}")
    st.write(f"Base Fabric Cost: ₹{base_cost:,.2f}")

    st.markdown("---")
    st.markdown(
        f"<h2 style='color:green;'>Final Total: ₹{final_price:,.2f}</h2>",
        unsafe_allow_html=True
    )
