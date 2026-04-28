import os
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk, ImageOps
import numpy as np
from tensorflow import keras
import pickle
from scipy import ndimage

# -------------------------
# Paths (GUI is inside gui_combined folder)
# -------------------------
BASE = os.path.join("..")
DIGIT_MODEL_PATH = os.path.join(BASE, "models", "digits", "digit_model.h5")
GURMUKHI_MODEL_PATH = os.path.join(BASE, "models", "gurmukhi", "gurmukhi_model.h5")
GURMUKHI_ENCODER_PATH = os.path.join(BASE, "models", "gurmukhi", "label_encoder.pkl")

# -------------------------
# Load models and encoder
# -------------------------
digit_model = keras.models.load_model(DIGIT_MODEL_PATH)
gurmukhi_model = keras.models.load_model(GURMUKHI_MODEL_PATH)
with open(GURMUKHI_ENCODER_PATH, "rb") as f:
    gurmukhi_encoder = pickle.load(f)
print("Gurmukhi encoder classes:", gurmukhi_encoder.classes_)


# -------------------------
# Optional mapping dictionary (numeric → Gurmukhi letter)
# Fill or extend as needed (kept exactly as you provided)
# -------------------------
mapping_dict = {
    "1": "ੳ,", "2": " ਅ", "3": "ੲ", "4": "ਸ", "5": "ਹ", "6": "ਕ",
    "7": "ਖ", "8": "ਗ", "9": "ਘ", "10": "ਙ",
    "11": "ਚ", "12": "ਛ", "13": "ਜ", "14": "ਝ", "15": "ਞ",
    "16": "ਟ", "17": "ਠ", "18": "ਡ", "19": "ਢ", "20": "ਣ",
    "21": "ਤ", "22": "ਥ", "23": "ਦ", "24": "ਧ", "25": "ਨ",
    "26": "ਪ", "27": "ਫ", "28": "ਬ", "29": "ਭ", "30": "ਮ",
    "31": "ਯ", "32": "ਰ", "33": "ਲ", "34": "ਵ", "35": "ੜ ",
    "36": "ਸ਼", "37": "ਖ਼","38": "ਗ਼", "39": "ਜ਼","40": "ਫ਼","41": "ਲ਼"
}

# -------------------------
# GUI setup
# -------------------------
root = tk.Tk()
root.title("Digit + Gurmukhi Recognition")

CANVAS_SIZE = 280
PREVIEW_SIZE = 28

canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="white", bd=2, relief="ridge")
canvas.grid(row=0, column=0, rowspan=6, padx=10, pady=10)

# Internal PIL image to draw on (grayscale)
image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=255)
draw = ImageDraw.Draw(image)

# Brush size control
brush_size_var = tk.IntVar(value=16)
tk.Label(root, text="Brush size").grid(row=0, column=1, sticky="w")
brush_slider = tk.Scale(root, from_=2, to=40, orient="horizontal", variable=brush_size_var)
brush_slider.grid(row=1, column=1, sticky="we", padx=6)

# Mode selection
mode_var = tk.StringVar(value="Digits")
tk.Label(root, text="Mode").grid(row=2, column=1, sticky="w")
mode_dropdown = ttk.Combobox(root, textvariable=mode_var, values=["Digits", "Gurmukhi"], state="readonly")
mode_dropdown.grid(row=3, column=1, sticky="we", padx=6)

# 28x28 preview area
preview_label = tk.Label(root, text="28×28 Preview")
preview_label.grid(row=4, column=1, sticky="w", padx=6)
preview_canvas = tk.Label(root, bd=2, relief="sunken")
preview_canvas.grid(row=5, column=1, padx=6, pady=6)

# Prediction output
output_label = tk.Label(root, text="Prediction:", font=("Arial", 12), anchor="w", justify="left")
output_label.grid(row=6, column=0, columnspan=2, sticky="we", padx=10, pady=(4,10))

# Choose resampling filter compatible with Pillow versions
try:
    resample_filter = Image.Resampling.LANCZOS
except AttributeError:
    resample_filter = Image.LANCZOS

# -------------------------
# Drawing functions
# -------------------------
def paint(event):
    r = brush_size_var.get()
    x1, y1 = event.x - r, event.y - r
    x2, y2 = event.x + r, event.y + r
    canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
    draw.ellipse([x1, y1, x2, y2], fill=0)
    update_preview()

def clear_canvas():
    canvas.delete("all")
    draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=255)
    update_preview()
    output_label.config(text="Prediction:")

canvas.bind("<B1-Motion>", paint)
canvas.bind("<Button-1>", paint)

# Preview update
def update_preview():
    preview = image.resize((PREVIEW_SIZE, PREVIEW_SIZE), resample_filter)
    display = preview.resize((PREVIEW_SIZE * 6, PREVIEW_SIZE * 6), Image.NEAREST)
    preview_tk = ImageTk.PhotoImage(display)
    preview_canvas.image = preview_tk
    preview_canvas.config(image=preview_tk)

update_preview()

# -------------------------
# Robust preprocessing (MNIST-like centering + normalization)
# -------------------------
def preprocess_pil_image(pil_img, canvas_size=CANVAS_SIZE, target_size=PREVIEW_SIZE, invert_if_needed=True):
    """
    Convert a PIL 'L' image of size canvas_size x canvas_size into a (1, target_size, target_size, 1)
    array suitable for model.predict. Steps:
      - Convert to grayscale numpy array
      - Optionally invert so strokes are dark on white background
      - Crop to bounding box of ink
      - Resize preserving aspect ratio to fit 20x20 box, paste centered into 28x28
      - Center by center of mass (MNIST style)
      - Normalize to [0,1] with 1 = stroke, 0 = background
    """
    img = pil_img.convert('L')
    arr = np.array(img).astype(np.uint8)

    # Heuristic invert: if background is dark, invert
    if invert_if_needed:
        if arr.mean() < 127:
            arr = 255 - arr

    # Binary ink mask (ink pixels = True)
    bw = (arr < 200).astype(np.uint8)
    if bw.sum() == 0:
        # empty drawing -> return blank input
        blank = np.zeros((target_size, target_size, 1), dtype=np.float32)
        return blank.reshape(1, target_size, target_size, 1)

    ys, xs = np.where(bw)
    minx, maxx = xs.min(), xs.max()
    miny, maxy = ys.min(), ys.max()
    crop = arr[miny:maxy+1, minx:maxx+1]

    # Resize preserving aspect ratio to fit in 20x20 box
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    crop_img = Image.fromarray(crop)
    crop_resized = crop_img.resize((new_w, new_h), resample_filter)

    # Create 28x28 white canvas and paste centered
    new_img = Image.new('L', (28, 28), color=255)
    left = (28 - new_w) // 2
    top = (28 - new_h) // 2
    new_img.paste(crop_resized, (left, top))

    # Center by center of mass
    arr28 = np.array(new_img).astype(np.float32)
    ink = (255 - arr28) / 255.0
    cy, cx = ndimage.center_of_mass(ink)
    if np.isnan(cx) or np.isnan(cy):
        cx, cy = 14, 14
    shiftx = int(np.round(14 - cx))
    shifty = int(np.round(14 - cy))
    arr_shifted = ndimage.shift(arr28, shift=(shifty, shiftx), mode='constant', cval=255)

    # Normalize: 1 = stroke, 0 = background
    final = (255.0 - arr_shifted) / 255.0
    final = final.reshape(1, target_size, target_size, 1).astype(np.float32)
    return final

# -------------------------
# Helper: predict for Gurmukhi with auto-polarity and debug image save
# -------------------------
def predict_gurmukhi_from_pil(pil_img):
    """
    Returns list of (display_label, confidence_percent) for top-3 predictions.
    Saves last_preprocessed.png for inspection and writes prediction_debug.txt.
    """
    # preprocess both polarities
    arr_inv = preprocess_pil_image(pil_img, invert_if_needed=True)
    arr_norm = preprocess_pil_image(pil_img, invert_if_needed=False)

    p_inv = gurmukhi_model.predict(arr_inv)[0]
    p_norm = gurmukhi_model.predict(arr_norm)[0]

    if p_inv.max() >= p_norm.max():
        chosen = p_inv
        arr_used = arr_inv
        used = "inverted"
    else:
        chosen = p_norm
        arr_used = arr_norm
        used = "normal"

    # compute top indices
    top_idx = chosen.argsort()[-3:][::-1]

    # DEBUG BLOCK
    debug_lines = []
    debug_lines.append(f"Used polarity: {used}")
    debug_lines.append(f"Top probs: {[float(p) for p in chosen[top_idx]]}")
    debug_lines.append(f"Top indices: {top_idx.tolist()}")

    for idx in top_idx:
        try:
            raw_label = gurmukhi_encoder.inverse_transform([idx])[0]
        except Exception:
            raw_label = gurmukhi_encoder.classes_[idx] if idx < len(gurmukhi_encoder.classes_) else str(idx)
        mapped = mapping_dict.get(str(raw_label), "<missing>")
        debug_lines.append(
            f"idx {idx} -> encoder raw '{raw_label}' -> mapping '{mapped}' -> conf {float(chosen[idx]):.4f}"
        )

    with open("prediction_debug.txt", "a", encoding="utf-8") as fh:
        fh.write("\n".join(debug_lines) + "\n\n")

    tmp = (arr_used[0, :, :, 0] * 255).astype("uint8")
    Image.fromarray(tmp).save("last_preprocessed.png")
    Image.fromarray(tmp).save(f"debug_preprocessed_{int(np.round(chosen.max()*10000))}.png")
    print("DEBUG:", debug_lines)

    # build results and return
    results = []
    for idx in top_idx:
        try:
            raw_label = gurmukhi_encoder.inverse_transform([idx])[0]
        except Exception:
            raw_label = gurmukhi_encoder.classes_[idx] if idx < len(gurmukhi_encoder.classes_) else str(idx)
        display_label = mapping_dict.get(str(raw_label), str(raw_label))
        results.append((display_label, float(chosen[idx]) * 100.0))
    return results



# -------------------------
# Prediction (uses preprocessing)
# -------------------------
def predict():
    # get PIL image from the drawing canvas (the 'image' PIL object)
    pil_img = image.copy()

    if mode_var.get() == "Digits":
        arr = preprocess_pil_image(pil_img, invert_if_needed=True)
        preds = digit_model.predict(arr)
        top = preds[0].argsort()[-3:][::-1]
        lines = ["Digits Top-3:"]
        for idx in top:
            lines.append(f"{idx}  {preds[0][idx]*100:.2f}%")
        output_label.config(text="\n".join(lines))
    else:
        # use the robust Gurmukhi helper that tries both polarities and saves debug image
        top3 = predict_gurmukhi_from_pil(pil_img)
        lines = ["Gurmukhi Top-3:"]
        for label, conf in top3:
            lines.append(f"{label}  {conf:.2f}%")
        output_label.config(text="\n".join(lines))

# Buttons
predict_btn = tk.Button(root, text="Predict", command=predict, width=12)
predict_btn.grid(row=7, column=0, sticky="w", padx=10, pady=(0,10))

clear_btn = tk.Button(root, text="Clear", command=clear_canvas, width=12)
clear_btn.grid(row=7, column=0, sticky="e", padx=10, pady=(0,10))

# Keyboard shortcuts
root.bind("<Control-c>", lambda e: clear_canvas())
root.bind("<Control-p>", lambda e: predict())

root.resizable(False, False)
root.mainloop()
