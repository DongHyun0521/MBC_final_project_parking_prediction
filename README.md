# 🅿️ 병원 주차 수요 예측 AI 서버

> KDT 선도기업형 훈련과정 **[에스트래픽] 스마트 모빌리티 DX Academy** 최종 프로젝트 (2026.03 ~ 2026.04) · 담당: **임동현 (팀장)**

날씨 · 대기질 · 공휴일 · 진료과별 예약 건수를 입력받아 **30분 단위 병원 주차 대수**를 예측하는 머신러닝 모델과 FastAPI 서버입니다.
[백엔드](https://github.com/DongHyun0521/MBC_final_project_back_end)가 30분마다 기상청 · 에어코리아 API와 예약 현황을 모아 이 서버를 호출하고, 결과는 관리자 대시보드 그래프로 보여줍니다.

---

## 🎯 예측 범위별 3개 모델

공공 예보 API마다 제공하는 기간과 항목이 달라서, **예보 범위에 맞춰 모델을 3개로 나눴습니다.**

| 모델 | 예측 범위 | 사용하는 예보 | 입력 피처 |
|---|---|---|---|
| `vshort` 초단기 | 현재 ~ 6시간 | 기상청 초단기예보 + 에어코리아 실시간 측정값 | 시간, 기온 · 강수 · 습도 · 풍속, PM10 · PM2.5 수치, 공휴일, 진료과별 예약 |
| `short` 단기 | 6시간 ~ 3일 | 기상청 단기예보 + 에어코리아 예보 등급 | 위와 같지만 대기질은 **등급**으로 |
| `mid` 중기 | 3일 ~ 10일 | 기상청 중기예보 | **일 단위** 기온 · 강수만 사용, 병원 운영시간 슬롯만 학습 |

- 예측할 때 API가 주지 않는 값을 학습에서도 빼서 **학습과 예측의 입력을 일치**시켰습니다. 예: 중기 모델에서는 습도 · 풍속 · 미세먼지를 제외하고, 기온 · 강수는 일 평균 · 일 합계로 바꿨습니다.
- 모델은 `RandomForestRegressor`(n_estimators=100)이고, R² · MAE · RMSE · sMAPE · 허용 오차 내 정확도 등으로 평가했습니다(`testing_model.py`).

---

## 📊 학습 데이터

| 데이터 | 출처 | 기간 |
|---|---|---|
| 날씨 (ASOS 시간별) | 기상청 기상자료개방포털 | 2015.01 ~ 2019.12, 2023.06 ~ 2025.10 |
| 대기질 (PM10 · PM2.5) | 에어코리아 | 같은 기간 |
| 공휴일 | 공공데이터포털 특일 정보 API | 같은 기간 |
| 진료과별 예약 · 주차 대수 | **시뮬레이션 데이터** (`preprocess/`) | 같은 기간 |

실제 병원 주차 기록을 구할 수 없어서, 병원 운영시간과 아래 요인을 반영한 **시뮬레이션으로 학습용 주차 대수를 만들었습니다.**
- 진료과별 예약 → 실제 방문 → 자차 이용률 → 입차, 그리고 주차 시간에 따른 회전율
- 날씨가 나쁘거나 미세먼지가 심할 때 방문 감소
- 응급실(야간 · 주말 가중치) · 입원환자 면회객 · 임직원 상시 주차
- 주차장 수용 한도를 넘으면 증가폭이 줄어드는 soft cap

> 따라서 모델 성능은 실제 주차장 데이터가 아니라 시뮬레이션 데이터 기준입니다.

---

## 🌐 API

`POST /parking_prediction`

```json
// 요청
{
  "forecast_type": "short",
  "target_datetime": "2026-03-29 14:30",
  "month": 3, "dayofweek": 6, "hour": 14, "minute": 30, "is_holiday": 0,
  "temp": 12.5, "rainfall_mm": 0.0,
  "pm10_grade": 2, "pm25_grade": 2,
  "예약_내과": 12, "예약_정형외과": 8
}

// 응답
{ "status": "success", "forecast_type": "short", "predicted_cars": 143 }
```

---

## 🛠 기술 스택

Python · pandas · NumPy · scikit-learn · joblib · FastAPI

---

## 📁 파일 구성

| 파일 | 내용 |
|---|---|
| `preprocess/` | 날씨 · 대기질 · 공휴일 전처리와 병합, 예약 · 주차 시뮬레이션 데이터 생성 |
| `training_model.py` | 초단기 · 단기 · 중기 모델 학습 |
| `testing_model.py` | 테스트 셋 평가와 대시보드 연동 시뮬레이션 |
| `server_parking_prediction.py` | 예측 FastAPI 서버 (port 8002) |
| `memo_parking_prediction.md` | 데이터 출처와 컬럼 정의 메모 |

> 원본 데이터(csv · xlsx)와 학습된 모델(pkl)은 저장소에 포함하지 않았습니다.

---

## ▶ 실행 방법

```bash
pip install pandas numpy scikit-learn joblib openpyxl fastapi uvicorn
python training_model.py              # features/ 아래에 모델 생성
python server_parking_prediction.py   # http://localhost:8002
```
