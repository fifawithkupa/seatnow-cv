"""
SeatNow 통합 점유 판정 (MVP)
- 객체 탐지(YOLOv8x) + 포즈 추정(YOLOv8x-pose) 결합

각 테이블 ROI마다:
  (1) 테이블 위에 사람 아닌 물체가 있음        → 점유
  (2) ROI 안에 '앉아있는' 사람이 있음           → 점유  (서있는 사람은 무시)
  둘 다 없음                                    → 비어있음

사용법:
  python3 seatnow.py "/경로/이미지.png"
"""

import sys
import math
from ultralytics import YOLO

# ---------- 설정 ----------
ROI_MARGIN = 0.3   # 테이블 박스를 이만큼 확장해서 ROI로 사용
CONF_TH = 0.3      # keypoint 신뢰도 임계값
ANGLE_TH = 110     # 앉음 판정 각도 임계값(도)

# 점유 신호로 안 치는 클래스 (좌석/가구/고정집기/동물)
EXCLUDE = {
    'chair', 'couch', 'dining table', 'bench',
    'potted plant', 'tv', 'refrigerator',
    'cat', 'dog',
}

# COCO keypoint 인덱스
L_SHO, R_SHO = 5, 6
L_HIP, R_HIP = 11, 12
L_KNE, R_KNE = 13, 14
L_ANK, R_ANK = 15, 16


# ---------- 기하 유틸 ----------
def center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def point_in_box(point, box, margin=0.0):
    px, py = point
    x1, y1, x2, y2 = box
    w, h = (x2 - x1), (y2 - y1)
    x1 -= w * margin; x2 += w * margin
    y1 -= h * margin; y2 += h * margin
    return x1 <= px <= x2 and y1 <= py <= y2


def angle(a, b, c):
    if a is None or b is None or c is None:
        return None
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    dot = ba[0] * bc[0] + ba[1] * bc[1]
    mag = math.hypot(*ba) * math.hypot(*bc)
    if mag == 0:
        return None
    return math.degrees(math.acos(max(-1, min(1, dot / mag))))


def get_kp(kpts, idx):
    x, y, c = kpts[idx]
    return (x, y) if c >= CONF_TH else None


def is_sitting(kpts):
    """17개 keypoint로 앉음 여부 (HKA OR Torso 각도 < 110°)"""
    for sho_i, hip_i, kne_i, ank_i in [
        (L_SHO, L_HIP, L_KNE, L_ANK),
        (R_SHO, R_HIP, R_KNE, R_ANK),
    ]:
        sho = get_kp(kpts, sho_i)
        hip = get_kp(kpts, hip_i)
        kne = get_kp(kpts, kne_i)
        ank = get_kp(kpts, ank_i)

        hka = angle(hip, kne, ank)
        if hka is not None and hka < ANGLE_TH:
            return True
        torso = angle(sho, hip, kne)
        if torso is not None and torso < ANGLE_TH:
            return True
    return False


# ---------- 메인 ----------
def main(image_path):
    det_model = YOLO('yolov8x.pt')
    pose_model = YOLO('yolov8x-pose.pt')
    names = det_model.names

    # 1) 객체 탐지
    det = det_model(image_path, conf=0.25, verbose=False)[0]
    tables, objects = [], []
    for b in det.boxes:
        cls = names[int(b.cls)]
        xyxy = b.xyxy[0].tolist()
        item = {'name': cls, 'box': xyxy, 'conf': float(b.conf), 'center': center(xyxy)}
        if cls == 'dining table':
            tables.append(item)
        elif cls == 'person' or cls in EXCLUDE:
            continue  # 사람은 포즈쪽에서 따로 처리, 가구는 무시
        else:
            objects.append(item)

    # 2) 포즈 추정 → 앉은 사람만 추출
    pose = pose_model(image_path, verbose=False)[0]
    seated_persons = []
    if pose.keypoints is not None and len(pose.keypoints) > 0:
        kpts_all = pose.keypoints.data
        pboxes = pose.boxes
        for i in range(len(kpts_all)):
            kpts = kpts_all[i].tolist()
            if is_sitting(kpts):
                pbox = pboxes.xyxy[i].tolist()
                seated_persons.append({'box': pbox, 'center': center(pbox)})

    # 3) 테이블별 점유 판정
    print(f"\n탐지: 테이블 {len(tables)}개 | 손님물체 {len(objects)}개 | 앉은사람 {len(seated_persons)}명")
    print("=" * 55)

    if not tables:
        print("테이블 미탐지 → 판정 불가 (fine-tuning 또는 수동 ROI 필요)")
    for i, t in enumerate(tables, 1):
        objs_in = [o for o in objects if point_in_box(o['center'], t['box'], ROI_MARGIN)]
        sit_in = [p for p in seated_persons if point_in_box(p['center'], t['box'], ROI_MARGIN)]
        occupied = bool(objs_in) or bool(sit_in)
        status = "🔴 점유" if occupied else "🟢 비어있음"
        print(f"\n테이블 #{i} (신뢰도 {t['conf']:.2f}) → {status}")
        if objs_in:
            obj_str = ', '.join(f"{o['name']}({o['conf']:.2f})" for o in objs_in)
            print(f"   물체: {obj_str}")
        if sit_in:
            print(f"   앉은 사람: {len(sit_in)}명")
        if not occupied:
            print(f"   (테이블 위 물체 없음 + 앉은 사람 없음)")

    # 4) 결과 이미지 저장 (객체 탐지 기준)
    det.save(filename='seatnow_result.jpg')
    print(f"\n결과 이미지 저장됨: seatnow_result.jpg")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('사용법: python3 seatnow.py "/경로/이미지.png"')
        sys.exit(1)
    main(sys.argv[1])
