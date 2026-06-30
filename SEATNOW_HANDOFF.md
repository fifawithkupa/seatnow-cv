# SeatNow CCTV 객체탐지 — Codex 인수인계 문서

> 이 문서는 SeatNow 좌석 점유 감지 시스템의 PoC를 다른 환경(Codex)에서 이어서 작업하기 위한 전체 컨텍스트입니다. 처음부터 끝까지 읽고 시작하세요.

---

## 0. 프로젝트 한 줄 요약

카페/식당의 **기존 CCTV 영상**만으로 좌석 점유 여부를 실시간 감지하는 시스템. 추가 하드웨어 센서 없음. 컴퓨터 비전(YOLOv8)으로 사람·물체를 탐지하고, 테이블 단위로 점유/비점유를 판정한다. 최종 목표는 손님이 방문 전에 빈자리를 확인하고, 카페 오너는 점유 패턴을 분석할 수 있는 SaaS.

---

## 1. 핵심 점유 판정 로직 (우리가 직접 설계한 것)

각 테이블 ROI(관심영역)마다 다음 OR 조건으로 판정한다:

```
(1) 테이블 ROI 내부에 '사람이 아닌 물체'가 있음        → 점유
        OR
(2) 테이블 ROI 내부에 '앉아있는' 사람이 있음           → 점유
        ↓
둘 다 없음                                            → 비어있음
```

**중요한 설계 결정들 (이유 포함):**

1. **물체 클래스를 일일이 구분하지 않는다.** cup인지 phone인지 정확히 맞출 필요 없이, "사람 아닌 무언가가 테이블 위에 있다"만 보면 점유로 친다. 이유: 물체 클래스 오판독(닌텐도 스위치를 폰으로 인식 등)이 점유 판정에 영향을 주지 않게 하기 위함. 더 견고함.

2. **서있는 사람은 무시한다.** 테이블 ROI 안에 사람이 겹쳐도, 그 사람이 '서있으면' 점유로 치지 않는다. 지나가는 손님/직원 때문에 빈 테이블이 점유로 오판되는 걸 막기 위함. 그래서 포즈 추정으로 앉음/서있음을 구분한다.

3. **의자/가구는 점유 신호에서 제외한다.** chair, couch, dining table, bench, potted plant, tv, refrigerator, cat, dog는 EXCLUDE 처리. 의자는 "좌석 자체"이지 "손님이 놓고 간 물건"이 아니므로.

---

## 2. 현재까지 구현 상태 (PoC 완료된 것)

전부 **pretrained 모델**로만 구현. 아직 fine-tuning 안 함.

| 기능 | 상태 | 사용 모델 |
|------|------|----------|
| 사람 탐지 | ✅ 잘 됨 | yolov8x.pt (pretrained) |
| 물체 탐지 (cup/phone/bag 등) | ✅ 잘 됨 | yolov8x.pt |
| 의자 탐지 | ✅ 잘 됨 | yolov8x.pt |
| **테이블 탐지** | ⚠️ **불안정** | yolov8x.pt |
| 포즈 추정 (앉음/서있음) | ✅ 잘 됨 | yolov8x-pose.pt (pretrained) |
| 테이블별 점유 판정 통합 | ✅ 작동 | 위 둘 결합 |

### 검증 결과 (실제 CCTV 스크린샷으로 테스트함)
- 사람 없이 물체만 있는 테이블 → 🔴 점유 판정 성공
- 빈 테이블 → 🟢 비어있음 판정 성공
- 앉은 사람 정확히 식별, 서있는 사람/직원 정확히 제외
- **문제**: 어둡거나 비스듬한 테이블은 pretrained가 못 잡음 → 테이블 미탐지 시 판정 불가

### 왜 fine-tuning이 필요한가 (다음 작업)
정면 사진에선 테이블을 거의 못 잡았고(1개만), CCTV 각도에선 나아졌지만 여전히 불안정(어두운 테이블 0개 탐지 케이스 발생). 우리 로직이 **테이블 ROI 기준**이라 테이블 탐지 실패가 치명적. 또한 사용자가 "손님들이 의자·테이블을 매우 자주 옮긴다"고 했으므로 수동 ROI는 부적합 → **테이블 자동 탐지 정확도를 fine-tuning으로 올려야 함**.

---

## 3. 포즈 추정 상세 (앉음 판정 알고리즘)

YOLOv8x-pose가 사람당 17개 관절 keypoint를 뽑음 (pretrained, 학습 불필요). 그 좌표로 각도만 계산.

```
COCO keypoint 인덱스:
  5 left_shoulder   6 right_shoulder
  11 left_hip       12 right_hip
  13 left_knee      14 right_knee
  15 left_ankle     16 right_ankle

판정 (좌우 양쪽 다리 각각 시도, 하나라도 통과하면 앉음):
  Test1. Hip-Knee-Ankle 각도 < 110°          → 앉음
  Test2. Torso(Shoulder-Hip-Knee) 각도 < 110° → 앉음
  최종: Test1 OR Test2
```

**중요**: 원래 Seatify 논문은 Test3(Hip-Knee 수직거리 비율)도 썼지만, 우리 테스트에서 **서서 상체를 숙인 사람을 앉음으로 오판**하는 문제가 있어서 **Test3는 제거**했다. 각도 2개(HKA OR Torso)만으로 더 정확했음. keypoint 신뢰도 임계값 CONF_TH=0.3.

---

## 4. 파일 구조 (현재)

작업 머신: MacBook Pro 15" 2018, Intel i7, 16GB RAM, GPU 없음(Intel UHD 630). **학습 불가, 추론만 가능.**

```
~/seatnow-cv/                  ← 작업 폴더 (가상환경 + 코드)
├── venv/                      ← Python 가상환경 (절대 건드리지 말 것)
├── yolov8x.pt                 ← 객체탐지 pretrained (자동 다운로드됨, ~130MB)
├── yolov8x-pose.pt            ← 포즈추정 pretrained (자동 다운로드됨, ~130MB)
├── occupancy_mvp.py           ← [구버전] 물체 점유만 판정
├── pose_judge.py              ← [구버전] 앉음/서있음만 판정
├── seatnow.py                 ← [현재 메인] 위 둘을 통합한 점유 판정
└── (결과 이미지들: seatnow_result.jpg 등)

~/Desktop/seatnow-poc/
└── sample_data/
    ├── test_cafe.jpg          ← 정면 카페 사진 (테이블 탐지 잘 안 됨)
    ├── images/
    ├── videos/
    └── 스크린샷 2026-06-29 오후 6.47.xx~6.48.xx.png  ← 실제 CCTV 각도 6장 (핵심 테스트셋)
```

### 환경 정보
- Python 3.9.6
- ultralytics (YOLOv8) 설치됨
- numpy는 1.x로 다운그레이드함 (`pip install "numpy<2"`). opencv가 numpy>=2를 원한다는 경고가 뜨지만 무시 가능 — 실제 동작엔 문제 없음.
- 가상환경 활성화: `source venv/bin/activate` (프롬프트에 (venv) 표시 확인)

---

## 5. 현재 메인 코드 (seatnow.py)의 핵심 파라미터

```python
ROI_MARGIN = 0.3   # 테이블 박스를 30% 확장해서 ROI로 사용 (의자/물체가 테두리 걸침 대응)
CONF_TH = 0.3      # keypoint 신뢰도 임계값
ANGLE_TH = 110     # 앉음 판정 각도 임계값(도)
EXCLUDE = {        # 점유 신호로 안 치는 클래스
    'chair', 'couch', 'dining table', 'bench',
    'potted plant', 'tv', 'refrigerator', 'cat', 'dog',
}
```

실행: `python3 seatnow.py "/경로/이미지.png"`

---

## 6. 다음 작업: Fine-tuning (이번 세션 목표)

### 목표
테이블(그리고 person, chair) 탐지 정확도를 올리기 위해 카페/식당 CCTV 환경에 맞게 YOLOv8 객체탐지 모델을 fine-tuning한다.

### 데이터 소스: Roboflow Universe
다음 공개 데이터셋들을 활용/조합 예정 (이미 라벨링되어 있음):
- **Seat Analysis** (universe.roboflow.com/seatanalysis/seat-analysis) — 클래스: empty-chair, occupied-chair-back/front/side, standing-person. 각도별 점유 라벨이 핵심.
- emptyoccupied (Deep Vachhani) — 1,070장, empty/occupied
- occupiednot-occupied (ML capstone) — 596장 + 학습된 모델 포함
- Person-on-Chair / Person-not-on-Chair — 82장, 앉음 여부 구분
- chair detection 2 — 1,262장
- chair+occupied+unoccupied+with object — 36장 (짐만 있는 케이스 포함)

> 단, 우리 로직은 "person + dining table 탐지 + 포즈 추정" 중심이므로, Roboflow 데이터셋의 클래스 체계가 우리와 다를 수 있음. **클래스 매핑/재정의가 필요**할 수 있다. 우리에게 진짜 필요한 건 정확한 person, table(, chair) 탐지.

### 학습 환경: Google Colab (무료 T4 GPU)
- 로컬 맥북은 GPU 없어서 학습 불가. 반드시 Colab에서 학습.
- Seatify 논문도 Colab에서 학습함.
- 학습 후 best.pt(weights)만 다운받아 로컬에서 추론.

### Fine-tuning 작업 순서 (제안)
1. Roboflow에서 데이터셋 선택 + 다운로드 (YOLOv8 형식으로 export)
2. 클래스 체계 정리 (우리가 필요한 클래스로 매핑: person, dining table, chair 중심)
3. 필요시 여러 데이터셋 merge
4. Colab 노트북 작성: YOLOv8 fine-tuning 스크립트
5. 학습 (yolov8x 또는 속도 위해 yolov8m/s 고려)
6. 검증: 우리 sample_data의 CCTV 스크린샷 6장으로 테이블 탐지 개선됐는지 확인
7. best.pt를 seatnow.py에 연결 (YOLO('yolov8x.pt') → YOLO('best.pt'))

---

## 7. 참고: Seatify 논문 (우리가 따른 레퍼런스)

**제목**: Seatify: A Real-Time Restaurant/Cafe Occupancy Monitoring System Using CCTV Feed
**출처**: ICARC 2026 (IEEE), DOI: 10.1109/ICARC68737.2026.11453649
**성격**: 스리랑카 Sabaragamuwa 대학 졸업 프로젝트. 상용 서비스 아님. 방법론 구현은 자유롭게 가능(특허 없음).

### 논문의 방법론 요약
- **객체 탐지**: 커스텀 YOLOv8x + ByteTrack. 레스토랑 CCTV 영상 수집(09:00~23:00, 1080p, 조명·가림·밀도 다양), 5분 간격 프레임 추출, 1,000프레임을 Roboflow로 person/chair/table 3클래스 라벨링, 70/20/10 분할, Colab에서 학습.
- **추적**: ByteTrack으로 프레임 간 고유 ID 유지 (가림/재진입 대응). → **우리 MVP에선 생략함** (점유 여부만 보면 되므로). 점유 시간 측정이 필요해지면 그때 도입.
- **포즈 추정**: YOLOv8x-pose, 17 keypoint, 3가지 각도 테스트의 OR 조합. → 우리는 Test3 빼고 2개만 사용.
- **좌석 매핑**: Euclidean distance로 의자→테이블, 사람→테이블 배정. IoU 방식은 밀집·가림 환경에서 불안정해 논문도 폐기함. → **우리 MVP는 의자 개별 매핑 안 하고 테이블 ROI 단위로 단순화함.**
- **수요 예측**: XGBoost Regressor (일별 R²=0.95, 시간별 R²=0.89). → 우리 MVP 범위 밖, 나중에.
- **프라이버시**: 모든 영상 처리를 카페 내 엣지 디바이스에서 수행, 백엔드엔 좌표만 전송. → 개인정보보호법 대응 측면에서 우리도 채택할 방향.

### 우리(SeatNow)가 Seatify와 다르게 가는 점
| Seatify | SeatNow MVP |
|---------|-------------|
| 의자 개별 탐지 + 의자→테이블 1:1 매핑 | 테이블 ROI 단위 판정 (단순화) |
| ByteTrack ID 추적 | 생략 (점유 여부만) |
| 포즈 3개 테스트 | 2개 (HKA OR Torso) |
| 물체 클래스 구분 | 구분 안 함 (person 아니면 다 점유 신호) |
| 점유=앉은사람만 | 앉은사람 OR 테이블 위 물체 |

---

## 8. 개인정보보호 관련 (수집 단계 주의)

실제 손님 CCTV를 학습에 쓰면 한국 개인정보보호법 이슈 있음. 대응:
- MVP/PoC 단계: Roboflow 공개 데이터셋 + (필요시) AI 합성/Blender 데이터로 학습 → 개인정보 이슈 회피
- 실제 카페 파일럿: 오너 계약에 "AI 학습 목적 데이터 활용 동의" 포함 + 얼굴 블러 익명화 후 학습 + 원본 일정기간 후 파기. 포즈 추정은 관절 좌표만 쓰므로 얼굴 블러해도 무방.

---

## 9. 향후 로드맵 (MVP 이후)
1. ✅ 물체 기반 점유 판정 (완료)
2. ✅ 포즈 기반 앉음/서있음 판정 (완료)
3. ✅ 둘 통합 (완료)
4. 🔜 **Fine-tuning으로 테이블 탐지 강화 (현재 작업)**
5. baseline 비교 (메뉴판·냅킨통 등 고정 물체를 빈 테이블 기준이미지로 걸러내기)
6. 영상(실시간 스트림) 처리 — 현재는 정지 이미지 1장 단위
7. 엣지 디바이스 배포 (라즈베리파이/Jetson Nano)
8. 백엔드 연동 (Supabase Realtime 등) → 앱 실시간 반영
9. 수요 예측 분석 대시보드 (XGBoost)

---

## 10. 기술 스택 방향 (참고)
- CV 추론: Python + Ultralytics YOLOv8 + OpenCV
- 학습: Google Colab (T4 GPU)
- 실시간 DB: Supabase Realtime (MySQL 대신 — 사용자가 Supabase 스택 선호)
- 백엔드: FastAPI 또는 Next.js API Route
- 엣지: 라즈베리파이 or Jetson Nano (RTSP로 CCTV 스트림 수신)

---

## 첫 작업 지시 예시 (이 문서 읽은 후)
"위 문서 다 파악했어. Fine-tuning부터 시작하자. 먼저 Roboflow에서 어떤 데이터셋을 어떻게 받을지, 클래스를 우리 로직(person/table 중심)에 맞게 어떻게 정리할지 계획 세워줘. 그다음 Colab 학습 노트북 만들자."
