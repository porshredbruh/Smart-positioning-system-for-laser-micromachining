#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Единый пайплайн:
  1. Снимок с камеры Basler или загрузка из файла
  2. Поиск квадрата + ортопроекция (top-down)
  3. Нейросеть -> маска -> контуры
  4. Предпросмотр с одобрением
  5. Перевод в мм + сохранение txt
  6. Рисование в EzCad2 через Input Coordinate

(0,0) — центр картинки = центр поля в EzCad2.

Использование:
  python pipeline.py photo.jpg --field 70
  python pipeline.py photo.jpg -f 70
  python pipeline.py photo.jpg
  python pipeline.py
"""

import cv2
import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from pypylon import pylon
from pywinauto import Application
import pyautogui
import ctypes
import time
import sys
import os
import argparse


# Настройки

EXPOSURE = 300000
ROI_RATIO = 0.6
TOPDOWN_SIZE = 1000
MODEL_PATH = "model.pth"
CONTOUR_FILE = "output_contour.txt"
OUTPUT_MM_FILE = "output_coords_mm.txt"

# EzCad2
EZCAD_TITLE = "EzCad2.14.11 - No title"
DELAY_ACTION = 0.4
DELAY_POINT = 0.08


# Раскладка

def force_english_layout():
    EN_US = 0x0409
    ctypes.windll.user32.ActivateKeyboardLayout(EN_US, 0)


# Камера (Basler)

def capture_frame():
    camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
    camera.Open()
    camera.ExposureAuto.SetValue("Off")
    camera.ExposureTime.SetValue(EXPOSURE)
    camera.GainAuto.SetValue("Off")
    camera.Gain.SetValue(0.0)
    camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    grab = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
    if not grab.GrabSucceeded():
        grab.Release()
        camera.StopGrabbing()
        camera.Close()
        raise RuntimeError("Не удалось захватить кадр с камеры")

    img = converter.Convert(grab).GetArray()
    grab.Release()
    camera.StopGrabbing()
    camera.Close()
    print("[OK] Снимок с камеры получен")
    return img


# Ортопроекция

def enhance_lines(gray):
    clahe = cv2.createCLAHE(3.0, (8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return edges


def angle_deviation(pts):
    angles = []
    for i in range(4):
        v1 = pts[i] - pts[i - 1]
        v2 = pts[(i + 1) % 4] - pts[i]
        angle = abs(math.degrees(math.atan2(v2[1], v2[0]) - math.atan2(v1[1], v1[0])))
        angle = angle if angle <= 180 else 360 - angle
        angles.append(angle)
    return sum(abs(a - 90) for a in angles) / 4


def rectangle_ratio(pts):
    pts = pts.reshape(4, 2)
    d1 = np.linalg.norm(pts[0] - pts[1])
    d2 = np.linalg.norm(pts[1] - pts[2])
    return min(d1, d2) / max(d1, d2)


def central_roi(gray, ratio=ROI_RATIO):
    h, w = gray.shape
    ch, cw = int(h * ratio), int(w * ratio)
    y1, y2 = (h - ch) // 2, (h + ch) // 2
    x1, x2 = (w - cw) // 2, (w + cw) // 2
    return gray[y1:y2, x1:x2], x1, y1


def find_quad(gray_roi):
    mask = enhance_lines(gray_roi)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best, best_score = None, -1
    h, w = gray_roi.shape
    img_center = np.array([w / 2, h / 2])

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.01 * h * w:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        approx = cv2.convexHull(approx)
        if len(approx) != 4:
            continue
        pts = approx.reshape(-1, 2)
        center = pts.mean(axis=0)
        dist = np.linalg.norm(center - img_center)
        score = area - dist * 5 + max(0, 10 - angle_deviation(pts))
        if score > best_score:
            best_score = score
            best = pts

    return best


def order_points(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def warp_to_topdown(img, pts, size=TOPDOWN_SIZE):
    src = order_points(pts)
    dst = np.array([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, H, (size, size))


def make_topdown(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    roi, x1, y1 = central_roi(gray)
    pts = find_quad(roi)
    if pts is None:
        print("  Квадрат не найден в ROI, пробую весь кадр...")
        pts = find_quad(gray)
        x1, y1 = 0, 0
    if pts is None:
        raise RuntimeError("Квадрат не найден на снимке")
    pts[:, 0] += x1
    pts[:, 1] += y1
    topdown = warp_to_topdown(img, pts)
    topdown = cv2.rotate(topdown, cv2.ROTATE_90_CLOCKWISE)
    print("[OK] Ортопроекция выполнена")
    return topdown


# Нейросеть

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        if not mid_ch:
            mid_ch = out_ch
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x):
        return self.conv(x)

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = DoubleConv(in_ch, out_ch, mid_ch=in_ch // 2)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy = x2.size()[2] - x1.size()[2]
        dx = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [dx//2, dx-dx//2, dy//2, dy-dy//2])
        return self.conv(torch.cat([x2, x1], dim=1))

class LaserVisionNet(nn.Module):
    def __init__(self, num_classes=1, dropout_p=0.1):
        super().__init__()
        resnet = models.resnet34(weights='IMAGENET1K_V1')
        self.enc1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.enc2 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.enc3 = resnet.layer2
        self.enc4 = resnet.layer3
        self.enc5 = resnet.layer4
        self.dropout = nn.Dropout2d(p=dropout_p)
        self.up5 = Up(512+256, 256)
        self.up4 = Up(256+128, 128)
        self.up3 = Up(128+64, 64)
        self.up2 = Up(64+64, 32)
        self.up1 = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.final_conv = nn.Conv2d(16, num_classes, 1)
        self.regressor = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)), nn.Flatten(),
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Linear(128, 3))
        self.aux_conv4 = nn.Conv2d(256, num_classes, 1)
        self.aux_conv3 = nn.Conv2d(128, num_classes, 1)
        self.aux_conv2 = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2)
        e4 = self.enc4(e3); e5 = self.enc5(e4)
        d5 = self.up5(e5, e4); d4 = self.up4(d5, e3)
        d3 = self.up3(d4, e2); d2 = self.up2(d3, e1); d1 = self.up1(d2)
        seg_out = self.final_conv(d1)
        ts = x.shape[2:]
        seg_out = F.interpolate(seg_out, size=ts, mode='bilinear', align_corners=False)
        aux4 = F.interpolate(self.aux_conv4(d5), size=ts, mode='bilinear', align_corners=False)
        aux3 = F.interpolate(self.aux_conv3(d4), size=ts, mode='bilinear', align_corners=False)
        aux2 = F.interpolate(self.aux_conv2(d3), size=ts, mode='bilinear', align_corners=False)
        return seg_out, self.regressor(e5), aux4, aux3, aux2


def get_inference_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def get_contours(mask_np, min_area=500, epsilon_factor=0.0005, max_points=100):
    mask_255 = (mask_np * 255).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask_255, cv2.MORPH_CLOSE, kernel)
    smoothed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(smoothed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    def limit_points(cnt, max_pts):
        if len(cnt) <= max_pts:
            return cnt
        idx = np.linspace(0, len(cnt) - 1, max_pts).astype(int)
        return cnt[idx]

    filtered = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        # Аппроксимация
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon_factor * peri, True)
        # Ограничение количества точек
        limited = limit_points(approx, max_points)
        filtered.append(limited)

    return filtered


def extract_contours(img_bgr):
    model = LaserVisionNet()
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    orig_w, orig_h = img_pil.size
    input_tensor = get_inference_transform()(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        seg_out, _, _, _, _ = model(input_tensor)
        probs = torch.sigmoid(seg_out).cpu().numpy().squeeze()
        mask_small = (probs > 0.7).astype(np.uint8)

    if mask_small.shape != (orig_h, orig_w):
        t = torch.from_numpy(mask_small).float().unsqueeze(0).unsqueeze(0)
        mask = F.interpolate(t, size=(orig_h, orig_w), mode='nearest').squeeze().numpy().astype(np.uint8)
    else:
        mask = mask_small

    min_area_threshold = int(orig_h * orig_w * 0.0005)
    contours = get_contours(mask, min_area=min_area_threshold)

    # Оставляем только центральный объект
    if len(contours) > 1:
        h, w = mask.shape
        center_img = np.array([w / 2, h / 2])
        best_contour = None
        best_dist = float("inf")
        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            dist = np.linalg.norm(np.array([cx, cy]) - center_img)
            if dist < best_dist:
                best_dist = dist
                best_contour = cnt
        if best_contour is not None:
            contours = [best_contour]
            print("[INFO] Найдено несколько объектов -> оставлен центральный")

    if not contours:
        raise RuntimeError("Контуры не найдены!")

    # Сохранение пиксельных координат
    with open(CONTOUR_FILE, 'w') as f:
        for cnt in contours:
            cnt = cnt.squeeze(1)
            if not np.array_equal(cnt[0], cnt[-1]):
                cnt = np.vstack([cnt, cnt[0]])
            for x, y in cnt:
                f.write(f"{int(x)} {int(y)}\n")
            f.write("\n")

    print(f"[OK] Контуры сохранены в {CONTOUR_FILE}")
    return contours


# Предпросмотр

def show_preview(topdown_img, contours, field_size_mm):
    h, w = topdown_img.shape[:2]
    preview = topdown_img.copy()
    cv2.drawContours(preview, contours, -1, (0, 255, 0), 2)
    cv2.rectangle(preview, (2, 2), (w - 3, h - 3), (0, 0, 255), 3)

    cv2.putText(preview, f"Field: {field_size_mm:.1f}x{field_size_mm:.1f} mm",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(preview, "Green: detected contour", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(preview, "(0,0) = center of image = center of EzCad field", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(preview, "Press 'y' to approve, 'n' to cancel", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Result segmentation", preview)
    print("\n[PREVIEW] (0,0) = центр картинки = центр поля EzCad2")
    print("  Нажми 'y' — одобрить, 'n' — отменить")

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key in (ord('y'), ord('Y')):
            cv2.destroyAllWindows()
            return True
        elif key in (ord('n'), ord('N')):
            cv2.destroyAllWindows()
            return False


# Координаты

def read_coordinates(filepath):
    coords = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 2:
                try:
                    coords.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue
    return coords


def normalize_coords_to_field(coords, field_size_mm):
    """
    Переводит пиксели topdown в мм. (0,0) = центр.
    Y инвертируется: в изображении Y вниз, в EzCad2 Y вверх.
    """
    mm_per_px = field_size_mm / TOPDOWN_SIZE
    result = []
    for x_px, y_px in coords:
        mm_x = (x_px - TOPDOWN_SIZE / 2) * mm_per_px
        mm_y = -(y_px - TOPDOWN_SIZE / 2) * mm_per_px  # инверсия Y
        result.append((mm_x, mm_y))

    xs = [c[0] for c in result]
    ys = [c[1] for c in result]
    print(f"  Реальный размер фигуры: {max(xs)-min(xs):.2f} x {max(ys)-min(ys):.2f} мм")
    print(f"  Центр фигуры: ({(min(xs)+max(xs))/2:.2f}, {(min(ys)+max(ys))/2:.2f}) мм")
    return result


def save_ezcad_lines(coords_mm, filepath, field_size_mm):
    with open(filepath, 'w') as f:
        f.write("# EzCad2 lines: X1_mm Y1_mm X2_mm Y2_mm\n")
        f.write(f"# FIELD_SIZE_MM = {field_size_mm}\n")
        f.write(f"# (0,0) = center\n")
        n = len(coords_mm) - 1
        if coords_mm[0] != coords_mm[-1]:
            n += 1
        f.write(f"# Total segments: {n}\n")

        for i in range(len(coords_mm) - 1):
            x1, y1 = coords_mm[i]
            x2, y2 = coords_mm[i + 1]
            f.write(f"{x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f}\n")
        if coords_mm[0] != coords_mm[-1]:
            x1, y1 = coords_mm[-1]
            x2, y2 = coords_mm[0]
            f.write(f"{x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f}\n")


# EzCad2: Рисование по координатам

def get_workspace_center(parent):
    rect = parent.rectangle()
    cx = (rect.left + 230 + rect.right - 270) // 2
    cy = (rect.top + 80 + rect.bottom - 25) // 2
    return cx, cy


def input_coordinate(wcx, wcy, mx, my):
    """Вводит одну точку: ПКМ -> Input coordinate -> X , Y -> OK."""
    # ПКМ -> контекстное меню
    pyautogui.click(wcx, wcy, button='right')
    time.sleep(DELAY_POINT)

    # "Input coordinate" (второй пункт)
    pyautogui.press('down')
    time.sleep(DELAY_POINT)
    pyautogui.press('down')
    time.sleep(DELAY_POINT)
    pyautogui.press('enter')
    time.sleep(DELAY_POINT)

    # EN раскладка через WinAPI
    force_english_layout()
    time.sleep(0.05)

    # Очистить поле
    pyautogui.hotkey('ctrl', 'a')
    time.sleep(0.02)

    # Ввод X , Y — пробелы через press, запятую через typewrite
    x_str = f"{mx:.4f}"
    y_str = f"{my:.4f}"
    pyautogui.typewrite(x_str, interval=0.008)
    pyautogui.press('space')
    pyautogui.typewrite(',', interval=0.008)
    pyautogui.press('space')
    pyautogui.typewrite(y_str, interval=0.008)
    time.sleep(0.02)

    # OK
    pyautogui.press('down')
    time.sleep(DELAY_POINT)
    pyautogui.press('enter')
    time.sleep(DELAY_POINT)


def draw_contour_in_ezcad(parent, coords_mm):
    """Рисует контур в EzCad2: Draw > Line, затем точки через Input Coordinate."""
    total = len(coords_mm)
    wcx, wcy = get_workspace_center(parent)

    # Draw > Line
    parent.type_keys("%d")  # Alt+D
    time.sleep(DELAY_ACTION)
    parent.type_keys("l")   # L — Line
    time.sleep(DELAY_ACTION)

    print(f"\n[INFO] Рисую контур: {total} точек...")

    for i, (mx, my) in enumerate(coords_mm):
        input_coordinate(wcx, wcy, mx, my)
        if (i + 1) % 50 == 0 or i == total - 1:
            print(f"  Точка {i + 1}/{total}: ({mx:.4f}, {my:.4f}) мм")

    # Замыкание
    if coords_mm[0] != coords_mm[-1]:
        mx, my = coords_mm[0]
        input_coordinate(wcx, wcy, mx, my)
        print(f"  [Замыкание] -> ({mx:.4f}, {my:.4f})")

    # ESC — завершить линию
    parent.type_keys("{ESCAPE}")
    time.sleep(DELAY_ACTION)
    print("[OK] Контур нарисован!")


# ======================== MAIN ========================

def main():
    parser = argparse.ArgumentParser(
        description="Лазер — Снимок -> Контуры -> EzCad2 (Windows)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Примеры:
  python pipeline.py photo.jpg --field 70
  python pipeline.py photo.jpg -f 70
  python pipeline.py photo.jpg
  python pipeline.py
""")
    parser.add_argument("image", nargs="?", default=None,
                        help="Путь к фото (если не указан — камера Basler)")
    parser.add_argument("-f", "--field", type=float, default=None,
                        help="Сторона поля лазера в мм (например 70)")
    args = parser.parse_args()

    image_path = args.image
    field_size_mm = args.field
    ezcad_title = args.title

    print("=" * 55)
    print("  Лазер — Снимок -> Контуры -> EzCad2 (Windows)")
    print("=" * 55)
    print(f"\n  Режим: {'фото из файла' if image_path else 'камера Basler'}")

    # Если --field не передан — спросить
    if field_size_mm is None:
        while True:
            try:
                field_size_mm = float(input("\nВведите сторону поля лазера в мм (например 70): "))
                if field_size_mm <= 0:
                    print("  Должно быть положительным!")
                    continue
                break
            except ValueError:
                print("  Введите число!")

    print(f"\n[INFO] Поле: {field_size_mm}x{field_size_mm} мм, (0,0) = центр")

    # ШАГ 1
    if image_path:
        print(f"\n[ШАГ 1] Загрузка '{image_path}'...")
        if not os.path.isfile(image_path):
            print(f"[ОШИБКА] Файл не найден: {image_path}"); sys.exit(1)
        img = cv2.imread(image_path)
        if img is None:
            print(f"[ОШИБКА] Не прочитать: {image_path}"); sys.exit(1)
        print("[OK] Загружено")
    else:
        print("\n[ШАГ 1] Камера Basler...")
        img = capture_frame()

    # ШАГ 2
    print("\n[ШАГ 2] Ортопроекция...")
    topdown = make_topdown(img)

    # ШАГ 3
    print("\n[ШАГ 3] Нейросеть -> контуры...")
    contours = extract_contours(topdown)
    print(f"  Контуров: {len(contours)}")

    # ШАГ 3.5
    print("\n[ШАГ 3.5] Предпросмотр...")
    if not show_preview(topdown, contours, field_size_mm):
        print("\n[ОТМЕНА]"); sys.exit(0)
    print("[OK] Одобрено")

    # ШАГ 4
    raw_coords = read_coordinates(CONTOUR_FILE)
    print(f"\n[ШАГ 4] Перевод в мм ({len(raw_coords)} точек)...")
    if len(raw_coords) < 3:
        print("[ОШИБКА] < 3 точек!"); sys.exit(1)

    coords_mm = normalize_coords_to_field(raw_coords, field_size_mm)
    save_ezcad_lines(coords_mm, OUTPUT_MM_FILE, field_size_mm)
    print(f"  Сохранено: {OUTPUT_MM_FILE}")

    # ШАГ 5
    print(f"\n[ШАГ 5] Подключение к EzCad2 ('{ezcad_title}')...")
    try:
        app = Application(backend="win32").connect(title=ezcad_title)
        parent = app.window(title=ezcad_title)
        parent.set_focus()
        time.sleep(0.5)
        print("[OK] Подключено")
    except Exception as e:
        print(f"[ОШИБКА] {e}")
        print("  Убедись что EzCad2 запущен и заголовок окна правильный.")
        sys.exit(1)

    print("\n" + "-" * 55)
    print("  ПЕРЕД РИСОВАНИЕМ:")
    print("  1. Рабочее поле видно")
    print("  2. Ничего не выделено")
    print("  3. НЕ ТРОГАЙ мышь/клавиатуру!")
    print(f"  4. Точек: {len(coords_mm)}")
    print("-" * 55)

    input("\nНажми ENTER чтобы начать рисование...")

    draw_contour_in_ezcad(parent, coords_mm)

    print("\n" + "=" * 55)
    print("  ГОТОВО!")
    print("=" * 55)
    print(f"\n  Координаты: {OUTPUT_MM_FILE}")
    print("\nДальнейшие действия в EzCad2:")
    print("  Ctrl+A -> выделить всё")
    print("  Ctrl+G -> сгруппировать")

    input("\nНажми ENTER для выхода...")


if __name__ == "__main__":
    main()
