# 실험 기록

## 2026-12-31 — 의심 매물 모델 가격비 특성 실험

- 목적: 판매 가격을 가격 추천값으로 나눈 `price_ratio` 특성을 추가해 의심 매물 분류 성능을 기존 모델과 비교한다.
- 설계서: [suspicious-design.md](./suspicious-design.md)
- 학습 스크립트: `src/train_suspicious_v2.py`
- 데이터: `data/listings_reported.csv`; 가격 추천값은 서비스 가격 모델 `models/price_model.pkl`로 계산
- 모델 파일: `models/suspicious_model_v2.pkl` (기존 `suspicious_model.pkl`은 덮어쓰지 않음)
- 특성: 기존 의심 매물 특성 + `price_ratio = price / recommended_price`
- 분할·시드: 층화 학습 80%·시험 20%, `random_state=42`
- 평가 임계값: 운영 설정과 같은 0.4; 학습 스크립트의 추가 비교 표는 0.2에서도 출력됨
- 기준선 모델 (`suspicious_model.pkl`, 임계값 0.4): 정밀도 0.9000, 재현율 0.4500, F1 0.6000, PR-AUC 0.6736; TN=1558, FP=2, FN=22, TP=18
- 가격비 모델 (`suspicious_model_v2.pkl`, 임계값 0.4): 정밀도 0.9706, 재현율 0.8250, F1 0.8919, PR-AUC 0.9422; TN=1559, FP=1, FN=7, TP=33
- 클래스별 지표: 정상(0) TN=1559, FP=1; 의심(1) FN=7, TP=33
- pytest: 4 passed, 1 failed. `test_suspicious_model_recall_is_at_least_half`가 서비스 모델의 재현율 0.4500으로 실패했다. 이번 비교 모델은 0.8250이지만 서비스 모델 또는 테스트 파일은 변경하지 않았다.
- 해석: 이 데이터의 고정 시험 세트와 임계값 0.4에서 가격비 특성 추가 모델이 개선됐지만, 라벨은 실제 사기 여부를 뜻하지 않으며 서비스 모델 교체는 별도 검토가 필요하다.
