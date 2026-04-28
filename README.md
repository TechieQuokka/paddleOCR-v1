# paddleOCR-v1

PP-OCRv5 기반 OCR 벤치마크 툴 (Rust + ONNX Runtime)

`oar-ocr` 크레이트를 사용해 PP-OCRv5 server 모델을 SROIE2019 데이터셋으로 평가합니다.

---

## 모델

| 파일 | 설명 |
|------|------|
| `pp-ocrv5_server_det.onnx` | 텍스트 검출 (server) |
| `pp-ocrv5_server_rec.onnx` | 텍스트 인식 (server) |
| `ppocrv5_dict.txt` | 문자 사전 |

> 모델 파일은 용량 문제로 git에 포함되지 않습니다. 별도로 다운로드 후 `./models/`에 배치하세요.

---

## 벤치마크 결과 (SROIE2019 test set, 347장)

| 지표 | 값 |
|------|----|
| Micro F1 | **0.9623** |
| Macro F1 | **0.9620** |
| Precision | 0.9743 |
| Recall | 0.9506 |
| Mean CER | 0.0600 |
| Avg Speed | 1244 ms/img (0.8 fps) |

- IoU threshold: 0.3
- Recognition score threshold: 0.5
- GPU: CUDA (ONNX Runtime)

---

## 시각화 예시

F1 0.85 미만 이미지에 대해 GT(초록/빨강)와 Pred(파랑/주황) bbox를 시각화합니다.

| 색상 | 의미 |
|------|------|
| 🟢 초록 | GT matched |
| 🔴 빨강 | GT unmatched (미검출) |
| 🔵 파랑 | Pred matched |
| 🟠 주황 | Pred unmatched (오검출) |

### X51005442388
![X51005442388](results/viz/X51005442388.jpg)

### X51005806718
![X51005806718](results/viz/X51005806718.jpg)

### X51006334742
![X51006334742](results/viz/X51006334742.jpg)

### X51006438346
![X51006438346](results/viz/X51006438346.jpg)

### X51006619503
![X51006619503](results/viz/X51006619503.jpg)

### X51006912976
![X51006912976](results/viz/X51006912976.jpg)

---

## 사용법

### 벤치마크

```bash
cargo run --release -- \
  --iou-thresh 0.3 \
  --max-rec-batch 8 \
  --viz-threshold 0.85
```

### 단일 이미지

```bash
cargo run --release -- \
  --single-image /path/to/image.jpg \
  --gt /path/to/gt.txt \
  --viz ./results/viz_output.jpg
```

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--split` | `test` | 데이터셋 split |
| `--data-root` | (경로) | SROIE2019 루트 경로 |
| `--model-dir` | `./models` | 모델 디렉토리 |
| `--output-dir` | `./results` | 결과 저장 경로 |
| `--iou-thresh` | `0.3` | IoU 매칭 threshold |
| `--rec-score-thresh` | `0.5` | 인식 confidence threshold |
| `--max-rec-batch` | `8` | 최대 recognition 배치 크기 (GPU OOM 시 줄이기) |
| `--viz-threshold` | - | 이 F1 미만 이미지 viz 저장 (벤치마크 모드) |
| `--single-image` | - | 단일 이미지 경로 |
| `--gt` | - | GT txt 파일 경로 (단일 이미지 모드) |
| `--viz` | - | 시각화 저장 경로 (단일 이미지 모드) |

---

## 의존성

```toml
oar-ocr = { version = "0.6.3", features = ["cuda"] }
imageproc = "0.25.0"
ab_glyph = "0.2.32"
```

CUDA 지원 ONNX Runtime이 필요합니다.
