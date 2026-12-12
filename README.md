# 🚦 Road Sign Detection with YOLOv8

Real-time detection of **4 road-sign classes** — Stop, Speed Limit, Traffic Light, Crosswalk — using a fine-tuned **YOLOv8n**, deployed as a **Streamlit** app (upload a photo → boxes, labels and confidence).

## Results (validation set)
| Metric | Score |
|---|---|
| mAP@50 | **0.965** |
| mAP@50-95 | 0.788 |
| Precision | 0.965 |
| Recall | 0.941 |

Inference ≈ 7.5 ms / image (GPU).

## Pipeline
1. Convert Pascal-VOC XML annotations → YOLO format
2. Split 80 / 10 / 10 (train / val / test) — 877 images
3. Fine-tune YOLOv8n (transfer learning)
4. Evaluate and deploy with Streamlit

## Run
```bash
pip install -r requirements.txt
streamlit run app.py      # uses best.pt
```

## Tech
Python · Ultralytics YOLOv8 · PyTorch · OpenCV · Streamlit

**Dataset:** [Road Sign Detection — Kaggle (andrewmvd)](https://www.kaggle.com/datasets/andrewmvd/road-sign-detection)

---
**Author:** Emad Mahmoud · [LinkedIn](https://www.linkedin.com/in/emad-mahmoud-09ab0a28a) · [GitHub](https://github.com/Emad-Mahmoud21)
