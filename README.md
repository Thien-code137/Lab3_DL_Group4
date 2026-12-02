# Lab 3 — Get started with Hugging Face

**Deep Learning · Group 4 · Sentiment Analysis & Fine-tuning**

![Python](https://img.shields.io/badge/Python-3.12-3776AB) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E) ![Model](https://img.shields.io/badge/Model-DistilBERT-2563EB) ![Dataset](https://img.shields.io/badge/Dataset-IMDb-0F766E)

Dự án thực hành sử dụng mô hình pretrained trên Hugging Face và fine-tuning DistilBERT để phân loại cảm xúc của nhận xét phim IMDb thành **NEGATIVE** và **POSITIVE**.

> **Kết quả nổi bật:** Accuracy 89% trên 200 mẫu test, F1-score Positive 90,18%. Đây là kết quả lịch sử đã lưu trong dự án, không phải một lần huấn luyện mới.

## Mục lục

- [1. Tổng quan và workflow](#1-tổng-quan-và-workflow)
- [2. Dữ liệu và EDA/PCA](#2-dữ-liệu-và-edapca)
- [3. Mô hình và huấn luyện](#3-mô-hình-và-huấn-luyện)
- [4. Kết quả thực nghiệm](#4-kết-quả-thực-nghiệm)
- [5. Cấu trúc dự án](#5-cấu-trúc-dự-án)
- [6. Hướng dẫn chạy](#6-hướng-dẫn-chạy)
- [7. Kết luận và tài liệu](#7-kết-luận-và-tài-liệu)

## 1. Tổng quan và workflow

|                    | Exercise 1                  | Exercise 2                   |
| ------------------ | --------------------------- | ---------------------------- |
| Mục tiêu           | Sử dụng mô hình có sẵn      | Fine-tuning cho IMDb         |
| Checkpoint đầu vào | DistilBERT fine-tuned SST-2 | DistilBERT base uncased      |
| Cập nhật trọng số  | Không                       | Có                           |
| Đầu ra             | Nhãn và score               | Metrics, dự đoán, checkpoint |

```mermaid
flowchart TD
    A[Lab 3 - Hugging Face] --> B[Exercise 1]
    A --> C[Exercise 2]
    B --> D[Pretrained SST-2 model]
    D --> E[Tokenization]
    E --> F[Inference - Softmax]
    F --> G[Sentiment label and score]
    C --> H[IMDb dataset]
    H --> I[Clean and split data]
    H --> J[EDA - TF-IDF - PCA]
    I --> K[DistilBERT tokenizer]
    K --> L[Trainer - Fine-tuning]
    L --> M[Validation - Select checkpoint]
    M --> N[Test evaluation]
    N --> O[Metrics and saved model]
```

PCA là nhánh phân tích bổ sung, không phải đầu vào của mô hình DistilBERT.

## 2. Dữ liệu và EDA/PCA

**Dataset:** `stanfordnlp/imdb` — phân loại cảm xúc nhị phân.

| Nhãn     |  Mã | Số mẫu train gốc | Tỷ lệ |
| -------- | --: | ---------------: | ----: |
| NEGATIVE |   0 |           12.500 |   50% |
| POSITIVE |   1 |           12.500 |   50% |
| Tổng     |     |           25.000 |  100% |

### 2.1. Phân phối nhãn

![Phân phối nhãn](class_distribution.png)

Dữ liệu train gốc cân bằng giữa hai lớp. Theo `eda_summary_by_class.csv`, độ dài trung bình lần lượt là 228,49 và 234,49 từ; không có giá trị thiếu được ghi nhận.

### 2.2. Phân phối độ dài review

![Phân phối độ dài](review_length_distribution.png)

Biểu đồ giúp khảo sát độ dài văn bản. Số từ trong EDA không đồng nhất với số token của DistilBERT.

### 2.3. PCA

![PCA](pca_visualization.png)

| Thông số PCA               |                        Giá trị |
| -------------------------- | -----------------------------: |
| Số mẫu từ train            |            1.000 (500 mỗi lớp) |
| Biểu diễn                  | TF-IDF, tối đa 1.000 đặc trưng |
| PC1                        |             0,9781% phương sai |
| PC2                        |             0,7144% phương sai |
| Tổng phương sai giải thích |                        1,6925% |

Hai thành phần chính chỉ giữ một phần nhỏ phương sai; không thể kết luận khả năng phân loại của DistilBERT từ biểu đồ PCA này.

### 2.4. Chia dữ liệu fine-tuning

| Tập        | Số mẫu cấu hình | Vai trò                     |
| ---------- | --------------: | --------------------------- |
| Train      |           1.000 | Cập nhật trọng số           |
| Validation |             200 | Theo dõi và chọn checkpoint |
| Test       |             200 | Đánh giá cuối               |

Train/validation được lấy từ train gốc, test từ test gốc. Notebook hiện tại làm sạch văn bản, xử lí các thẻ HTML, kiểm tra trùng lặp và phân chia dữ liệu phục vụ huấn luyện.

## 3. Mô hình và huấn luyện

| Tham số                  | Giá trị mặc định                     |
| ------------------------ | ------------------------------------ |
| Model                    | `distilbert/distilbert-base-uncased` |
| Epochs                   | 2                                    |
| Batch size               | 8                                    |
| Learning rate            | 2e-5                                 |
| Weight decay             | 0.01                                 |
| Max length               | 256 token                            |
| Seed                     | 42                                   |
| Optimizer / Loss         | AdamW / Cross-entropy                |
| Chọn checkpoint hiện tại | Validation loss thấp nhất            |

Tokenizer tạo `input_ids` và `attention_mask`; `DataCollatorWithPadding` thực hiện padding động. `Trainer` quản lý huấn luyện và đánh giá validation.

Trong mỗi Batch, mô hình thực hiện Forward Propagation để đưa ra kết quả dự đoán. Sau đó, hàm Cross-entropy được sử dụng để tính toán sai số giữa kết quả dự đoán và nhãn thực tế.

Tiếp theo, Backpropagation tính toán Gradient và AdamW cập nhật trọng số của mô hình nhằm giảm sai số.
Quá trình này được lặp lại qua các Batch và Epoch.

Đây chính là điểm khác biệt cốt lõi giữa `Exercise 1` và `Exercise 2`. `Exercise 1` chỉ sử dụng mô hình để dự đoán, còn `Exercise 2` thực sự thực hiện quá trình học và cập nhật trọng số.

## 4. Kết quả thực nghiệm

Các biểu đồ dưới đây dựa trên `training_log.csv`, `best_val_loss.json` và `outputs/exercise2/` của lần chạy lịch sử A.

### 4.1. Monitoring

![Validation loss](assets/readme/validation_loss.png)

![Validation accuracy](assets/readme/validation_accuracy.png)

| Epoch | Validation loss | Validation accuracy |
| ----: | --------------: | ------------------: |
| **1** |    **0,283972** |           **90,5%** |
|     2 |        0,299779 |               89,5% |

Epoch 1 tốt hơn trên cả hai chỉ số. Lần chạy A chọn `checkpoint-125` theo validation accuracy. Chỉ có hai bản ghi validation; không đủ dữ liệu để kết luận chắc chắn về overfitting hoặc vẽ train loss lịch sử.

### 4.2. Test metrics

![Test metrics](assets/readme/test_metrics.png)

| Metric    | NEGATIVE | POSITIVE | Macro average |
| --------- | -------: | -------: | ------------: |
| Precision |   88,51% |   89,38% |        88,94% |
| Recall    |   86,52% |   90,99% |        88,75% |
| F1-score  |   87,50% |   90,18% |        88,84% |
| Support   |       89 |      111 |    200 (tổng) |

**Accuracy: 89%** — 178 dự đoán đúng, 22 dự đoán sai.

### 4.3. Confusion matrix

![Confusion matrix](outputs/exercise2/confusion_matrix.png)

| Nhãn thật / Dự đoán | NEGATIVE | POSITIVE |
| ------------------- | -------: | -------: |
| NEGATIVE            |   **77** |       12 |
| POSITIVE            |       10 |  **101** |

Mô hình nhận diện đúng 77 review tiêu cực và 101 review tích cực. Test lịch sử có 89 mẫu negative và 111 mẫu positive, không phải tập test cân bằng của notebook hiện tại.

Xem [metrics JSON](outputs/exercise2/test_metrics.json), [classification report](outputs/exercise2/classification_report.txt) và [test predictions](outputs/exercise2/test_predictions.csv).

## 5. Cấu trúc dự án

```text
Lab3_DL_Group4-main/
├── assets/readme/             # Biểu đồ tổng hợp cho README
├── configs/default.json       # Tham số huấn luyện
├── data/README.md             # Hướng dẫn dữ liệu
├── docs/                      # Tài liệu kỹ thuật
├── notebooks/
│   ├── 01_exercise1_sentiment.ipynb
│   ├── 02_exercise2_finetuning.ipynb
│   └── README.md
├── outputs/exercise2/         # Kết quả lịch sử A
├── reports/                   # Báo cáo nhóm
├── src/                       # Data, model, train, evaluate, predict...
├── tests/                     # Unit tests
├── Lab3_EDA_PCA_fixed.ipynb    # EDA/PCA độc lập
├── main.py                    # Entry point
├── requirements.txt
└── README.md
```

## 6. Hướng dẫn chạy

### VS Code / Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt ipykernel
```

Mở notebook, chọn kernel `.venv` và Run All. Cần Internet để tải model và IMDb lần đầu; GPU được khuyến nghị.

1. [Exercise 1 — Sentiment Analysis](notebooks/01_exercise1_sentiment.ipynb)
2. [Exercise 2 — Fine-tuning](notebooks/02_exercise2_finetuning.ipynb)

Hai notebook chạy độc lập. Exercise 2 mặc định `QUICK_TEST=False`, `RUN_TRAIN=True`. Kết quả mới được lưu trong `outputs/practice3_<RUN_ID>/`; Exercise 1 lưu trong `outputs/exercise1_<timestamp>/`.

### Chạy bằng terminal (tùy chọn)

```powershell
.\.venv\Scripts\python.exe -m src.sentiment --text "I love this movie!"
.\.venv\Scripts\python.exe main.py --config configs/default.json --output outputs/new_run
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Pipeline module và notebook có khác biệt trong chuẩn bị dữ liệu. Không ghép metric giữa các lần chạy. ZIP không chứa toàn bộ IMDb hoặc trọng số fine-tuned sẵn.

## 7. Kết luận và tài liệu

Lab 3 minh họa hai cách sử dụng pretrained model: inference trực tiếp và fine-tuning cho miền dữ liệu IMDb. Kết quả lịch sử đạt 89% accuracy, nhưng cần huấn luyện lại để xác nhận kết quả của notebook hiện tại. PCA chỉ phục vụ khám phá dữ liệu.

- [Đề bài](docs/ASSIGNMENT_LAB3.md)
- [EDA/PCA](docs/EDA_PCA.md)
- [Đối chiếu thực nghiệm](docs/EXPERIMENTS.md) — có tham chiếu notebook lịch sử không còn trong ZIP hiện tại.
- [Báo cáo Lab 3](reports/Lab3_Report.md)
- [Hugging Face — Fine-tuning](https://huggingface.co/docs/transformers/en/training#fine-tune-a-pretrained-model)
- [Hugging Face — Sentiment Analysis](https://huggingface.co/blog/sentiment-analysis-python)

---

**Deep Learning — Group 4 | Lab 3**
