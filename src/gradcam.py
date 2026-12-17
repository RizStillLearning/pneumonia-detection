import numpy as np
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

CAM_METHODS = {"Grad-CAM": GradCAM, "Grad-CAM++": GradCAMPlusPlus}


def create_cam(model, method="Grad-CAM"):
    return CAM_METHODS[method](model=model, target_layers=[model.relu])


def get_heatmap(cam, image, device):
    """Membuat heatmap bernilai 0 sampai 1 dengan ukuran yang sama dengan citra."""
    input_tensor = image.unsqueeze(0).to(device)
    targets = [BinaryClassifierOutputTarget(1)]
    heatmap = cam(input_tensor=input_tensor, targets=targets)
    return heatmap[0]


def get_box_mask(boxes, img_size):
    """Mengubah daftar bounding box (skala 1024) menjadi mask."""
    mask = np.zeros((img_size, img_size), dtype=bool)
    scale = img_size / 1024
    for x, y, width, height in boxes:
        x1 = round(x * scale)
        y1 = round(y * scale)
        x2 = round((x + width) * scale)
        y2 = round((y + height) * scale)
        mask[y1:y2, x1:x2] = True
    return mask


def pointing_game(heatmap, mask):
    row, col = np.unravel_index(heatmap.argmax(), heatmap.shape)
    return int(mask[row, col])


def energy_ratio(heatmap, mask):
    if heatmap.sum() == 0:
        return 0.0
    return heatmap[mask].sum() / heatmap.sum()


def iou_score(heatmap, mask):
    heatmap_area = heatmap >= 0.5
    intersection = (heatmap_area & mask).sum()
    union = (heatmap_area | mask).sum()
    return intersection / union


def dice_score(heatmap, mask):
    heatmap_area = heatmap >= 0.5
    intersection = (heatmap_area & mask).sum()
    return 2 * intersection / (heatmap_area.sum() + mask.sum())
