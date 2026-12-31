# KWML

판매자에게 중고 상품 가격을 추천하고, 상품 사진 카테고리를 분류하며, 운영자가 확인할 의심 매물을 표시하는 Streamlit 애플리케이션입니다.

## 실행 방법

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3 -m pip install -r requirements.txt
streamlit run app.py
```

테스트는 다음 명령으로 실행합니다.

```powershell
py -3 -m pytest tests -q
```

## 주요 기능

- 판매자용 가격 추천
- 상품 사진의 가방·노트북·신발·의류·휴대폰 카테고리 분류
- 운영자용 의심 매물 검토 후보 표시

## 데이터 출처

- `data/listings.csv`: 가격 추천 학습·평가용 매물 데이터
- `data/listings_reported.csv`: 의심 매물 분류 학습·평가용 매물 데이터
- `data/images/attribution.csv`: 사진별 출처와 식별자 목록
- 카테고리 사진의 출처는 `attribution.csv`에 기록된 Open Images Dataset V7 (Google)입니다.

원본 이미지 폴더(`data/images/`)와 실전 사진 폴더(`photos_real/`)는 저장소 용량과 이용 조건을 고려해 Git에서 제외합니다. 출처 목록은 포함합니다.

## 프로젝트 구조

- `app.py`: Streamlit 애플리케이션
- `src/`: 모델 학습·평가 스크립트
- `models/`: 앱이 사용하는 모델과 설정·평가 결과
- `docs/`: 설계서·실험 기록·평가 시각화
- `tests/`: 데이터·모델 pytest
