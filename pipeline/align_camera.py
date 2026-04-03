#!/usr/bin/env python3
import cv2
import numpy as np
import math
from pypylon import pylon

# Настройки

WINDOW_NAME = "Laser Square Alignment"

THRESH = {
    "pos_good": 2.0,
    "pos_warn": 6.0,
    "angle_good": 0.15,
    "angle_warn": 0.4
}

ALPHA = 0.3       # EMA сглаживание
ROI_RATIO = 0.6   # ROI 60% центра
EXPOSURE = 300000


# Обработка изображения

def enhance_lines(gray):
    clahe = cv2.createCLAHE(3.0, (8,8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    edges = cv2.Canny(gray, 50, 150)
    # Морфология для склеивания разрывов
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return edges


# Геометрия

def angle_deviation(pts):
    angles=[]
    for i in range(4):
        v1 = pts[i]-pts[i-1]
        v2 = pts[(i+1)%4]-pts[i]
        angle = abs(math.degrees(math.atan2(v2[1],v2[0])-math.atan2(v1[1],v1[0])))
        angle = angle if angle<=180 else 360-angle
        angles.append(angle)
    return sum(abs(a-90) for a in angles)/4

def square_geometry(pts):
    center = pts.mean(axis=0)
    pts_sorted = pts[np.argsort(pts[:,1])]
    top = pts_sorted[:2]
    top = top[np.argsort(top[:,0])]
    dx = top[1][0]-top[0][0]
    dy = top[1][1]-top[0][1]
    angle = math.degrees(math.atan2(dy,dx))
    return center.astype(int), angle

def compare_squares(ref_center, ref_angle, cur_center, cur_angle):
    return {"dx":cur_center[0]-ref_center[0],
            "dy":cur_center[1]-ref_center[1],
            "d_angle":cur_angle-ref_angle}

def evaluate_alignment(diff):
    dpos = math.hypot(diff["dx"],diff["dy"])
    da = abs(diff["d_angle"])
    if dpos<THRESH["pos_good"] and da<THRESH["angle_good"]:
        return "OK",(0,255,0)
    if dpos<THRESH["pos_warn"] and da<THRESH["angle_warn"]:
        return "ALIGN",(0,165,255)
    return "MOVE",(0,0,255)

def visualize_alignment(gray, ref_pts, ref_center, cur_pts, cur_center, diff):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    status,color = evaluate_alignment(diff)
    if ref_pts is not None:
        shift = cur_center - ref_center
        ref_overlay = ref_pts + shift
        cv2.polylines(vis,[ref_overlay.astype(int)],True,color,2,cv2.LINE_AA)
    if cur_pts is not None:
        cv2.polylines(vis,[cur_pts.astype(int)],True,(0,255,0),2,cv2.LINE_AA)
    lines = [
        f"Move X: {diff['dx']:+.1f} px",
        f"Move Y: {diff['dy']:+.1f} px",
        f"Rotate: {diff['d_angle']:+.2f} deg",
        f"Status: {status}"
    ]
    for i,text in enumerate(lines):
        cv2.putText(vis,text,(20,40+i*32),cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,color if i==3 else (255,255,255),2,cv2.LINE_AA)
    return vis


# ROI

def central_roi(gray, ratio=ROI_RATIO):
    h,w = gray.shape
    ch,cw = int(h*ratio), int(w*ratio)
    y1,y2 = (h-ch)//2,(h+ch)//2
    x1,x2 = (w-cw)//2,(w+cw)//2
    roi = gray[y1:y2,x1:x2]
    return roi,x1,y1


# Поиск четырехугольника

def find_quad(gray_roi):
    mask = enhance_lines(gray_roi)
    contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best=None
    best_score=-1
    h,w = gray_roi.shape
    img_center = np.array([w/2,h/2])
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.01*h*w:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02*peri, True)
        approx = cv2.convexHull(approx)
        if len(approx) != 4:
            continue
        pts = approx.reshape(-1,2)
        center = pts.mean(axis=0)
        dist = np.linalg.norm(center-img_center)
        score = area - dist*5 + max(0,10-angle_deviation(pts))
        if score > best_score:
            best_score=score
            best=pts
    return best


# Pylon Camera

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

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print("Camera started | R - capture reference | ESC - exit")

ref_square = None
last_center = None
last_angle = None
last_pts = None


# main loop

while camera.IsGrabbing():
    grab = camera.RetrieveResult(1000,pylon.TimeoutHandling_ThrowException)
    if not grab.GrabSucceeded():
        grab.Release()
        continue
    img = converter.Convert(grab).GetArray()
    grab.Release()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    roi, x1, y1 = central_roi(gray)
    pts = find_quad(roi)
    if pts is not None:
        pts[:,0] += x1
        pts[:,1] += y1
        center, angle = square_geometry(pts)

        # EMA сглаживание
        if last_center is not None:
            center = ALPHA*center + (1-ALPHA)*last_center
            angle = ALPHA*angle + (1-ALPHA)*last_angle
            pts = ALPHA*pts + (1-ALPHA)*last_pts
        last_center,last_angle,last_pts = center,angle,pts

        if ref_square is not None:
            diff = compare_squares(ref_square[0],ref_square[1],center,angle)
            vis = visualize_alignment(gray,ref_square[2],ref_square[0],pts,center,diff)
            cv2.imshow(WINDOW_NAME,vis)
        else:
            cv2.polylines(img,[pts.astype(int)],True,(0,255,0),2)
            cv2.imshow(WINDOW_NAME,img)
    else:
        if last_pts is not None and ref_square is not None:
            diff = compare_squares(ref_square[0],ref_square[1],last_center,last_angle)
            vis = visualize_alignment(gray,ref_square[2],ref_square[0],last_pts,last_center,diff)
            cv2.imshow(WINDOW_NAME,vis)
        else:
            cv2.imshow(WINDOW_NAME,img)

    key = cv2.waitKey(1) & 0xFF
    if key == 27: break
    if key == ord('r') and pts is not None:
        ref_square = (center, angle, pts.copy())
        print("Reference captured")

camera.StopGrabbing()
camera.Close()
cv2.destroyAllWindows()
