# image_ops.py
import cv2
import numpy as np

def to_gray_uint8(img):
    """Converts an image to 8-bit grayscale."""
    if img is None:
        raise ValueError("Failed to read image")
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img

def gamma_correction(img, gamma=1.0):
    """Applies gamma correction to an image."""
    inv = 1.0 / max(gamma, 1e-6)
    x = img.astype(np.float32) / 255.0
    y = np.power(x, inv)
    return np.clip(y * 255.0, 0, 255).astype(np.uint8)

def gaussian_blur(img, ksize=3, sigma=1.0):
    """Applies Gaussian blur to an image."""
    k = int(max(3, ksize) // 2 * 2 + 1)
    return cv2.GaussianBlur(img, (k, k), sigmaX=float(sigma))

def unsharp_mask(img, ksize=5, amount=1.0, sigma=1.0):
    """Applies an unsharp mask to sharpen an image."""
    blur = cv2.GaussianBlur(img, (int(ksize)//2*2+1, int(ksize)//2*2+1), sigmaX=float(sigma))
    sharpened = cv2.addWeighted(img, 1 + amount, blur, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def hist_equalisation(img):
    """Applies histogram equalization."""
    return cv2.equalizeHist(img)

def contrast_stretch(img, low=1, high=99):
    """Stretches the contrast of an image."""
    low = float(np.clip(low, 0, 99))
    high = float(np.clip(high, low + 0.1, 100))
    p_low, p_high = np.percentile(img, (low, high))
    if p_high - p_low < 1e-6:
        return img.copy()
    out = (img.astype(np.float32) - p_low) * (255.0 / (p_high - p_low))
    return np.clip(out, 0, 255).astype(np.uint8)