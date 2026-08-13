# Vocal Synthesis Project

정식 사용 권한을 확보한 일본어 노래 데이터셋을 준비하고 Apple Silicon에서 DiffSinger 음향 모델을 학습하기 위한 도구 모음입니다.

## 작업 과정

1. 각 노래와 일본어 가사 문서를 검증합니다.
2. Mel-Band RoFormer 모델로 보컬을 분리합니다.
3. Whisper Large V3로 타임스탬프 초안을 생성합니다.
4. 프레이즈 단위 클립을 내보내고 Narabas로 일본어 음소를 정렬합니다.
5. 정렬 보고서를 검토하고 DiffSinger를 학습합니다.

## 포함된 도구

- `prepare_song.py`: 노래 폴더를 검증하고 가사 매니페스트를 생성합니다.
- `separate_vocals.py`: 보컬 스템을 분리합니다.
- `transcribe_song.py`: 일본어 타임스탬프 초안을 생성합니다.
- `prepare_diffsinger_dataset.py`: DiffSinger용 클립과 레이블을 내보냅니다.
- `align_diffsinger_phonemes.py`: 음소 길이 정보를 생성합니다.
- `build_review_site.py`: 로컬 청취 검토 페이지를 생성합니다.
- `apply_review_decisions.py`: 승인된 검토 결정을 반영합니다.

## 요구 사항

- Apple Silicon Mac
- Python 3.10 이상
- FFmpeg
- OpenVPI DiffSinger
- 합법적인 사용 권한을 확보한 노래 데이터셋

Python 의존성을 설치합니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`configs/diffsinger_acoustic.example.yaml`을 복사한 뒤 예시 경로를 실제 경로로 바꾸고, DiffSinger의 표준 전처리 및 학습 명령과 함께 사용하세요.

오디오, 가사, 생성된 데이터셋, 모델 가중치, 비공개 실험 설정은 의도적으로 이 저장소에서 제외했습니다.
