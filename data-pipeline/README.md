# 🚀 Customer Churn MLOps System (Updated)

Hệ thống MLOps end-to-end cho dự báo khách hàng rời bỏ (Churn), tích hợp Feature Store, Tracking, Registry và Monitoring.

## 🛠 1. Prerequisites & Infrastructure

### Tạo Network chung
```bash
docker network create aio-network
```

### Thiết lập Infrastructure (MLflow + MySQL + MinIO)
**Lưu ý:** Trước khi chạy, cần phân quyền cho thư mục data để tránh lỗi `Permission denied` của MySQL.

```bash
cd infra/docker/mlflow
# Tạo file .env
cat <<'ENV' > .env
MYSQL_DATABASE=mlflow
MYSQL_USER=mlflow
MYSQL_PASSWORD=mlflow
MYSQL_ROOT_PASSWORD=root
AWS_ACCESS_KEY_ID=minio
AWS_SECRET_ACCESS_KEY=minio123
ENV

# Fix quyền ghi cho MySQL (Quan trọng cho WSL/Linux)
mkdir -p mysql_data minio_data
sudo chown -R 999:999 mysql_data
```

### Khởi chạy Infra
```bash
cd ../ # Quay lại infra/docker
chmod +x run.sh
# Fix lỗi định dạng Windows cho script
find . -name "*.sh" -exec sed -i 's/\r$//' {} +
./run.sh up
```

---

## 📊 2. Data Pipeline (DVC + Feast)

### Cấu hình DVC và Data
Nếu gặp lỗi kết nối S3, hãy trỏ endpoint về IP local.

```bash
cd ../../../data-pipeline # Quay về gốc dự án rồi vào data-pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Cấu hình remote local (tránh lỗi localhost trên WSL)
dvc remote modify mys3 --local endpointurl http://127.0.0.1:9000
dvc pull --force
```

### Feature Store (Feast)
```bash
# Start Redis
docker run -d --name redis-feast -p 6379:6379 redis:7.2-bookworm

# Materialize data
cd churn_feature_store/churn_features/feature_repo
python prepare_feast_data.py
feast apply
feast materialize-incremental $(date +%Y-%m-%d)
```

---

## 🤖 3. Model Pipeline (Train - Eval - Register)

**Lưu ý cực kỳ quan trọng:** Luôn `export PYTHONPATH` và đảm bảo script dùng `python3`.

### Thiết lập quyền và định dạng
```bash
cd ../../../../model_pipeline/src/run_sh
# Cấp quyền thực thi và fix định dạng cho toàn bộ script
find . -name "*.sh" -exec chmod +x {} +
find . -name "*.sh" -exec sed -i 's/\r$//' {} +
```

### Huấn luyện (Train)
Sử dụng đường dẫn tuyệt đối hoặc tương đối từ gốc dự án để tránh lỗi "File not found".
```bash
export PYTHONPATH="/home/an_oan/aio2025-mlops-project01/model_pipeline"

./train.sh \
  --config ../config/logistic_regression.yaml \
  --training-data-path ../../../data-pipeline/churn_feature_store/churn_features/feature_repo/data/processed_churn_data.parquet
```
*(Nếu gặp lỗi `TypeError: ... multi_class`, hãy xóa dòng `multi_class` trong file `.yaml`)*.

### Đánh giá & Đăng ký (Eval & Register)
Sử dụng **Run ID** lấy từ bước Train.
```bash
# Evaluate (Dùng ID từ log của Train)
./eval.sh \
  --run-id <RUN_ID_TRAIN> \
  --config ../config/logistic_regression.yaml \
  --eval-data-path ../../../data-pipeline/churn_feature_store/churn_features/feature_repo/data/processed_churn_data.parquet

# Register
./register.sh \
  --run-id <RUN_ID_TRAIN> \
  --model-name logistic_regression_churn
```

---

## 🌐 4. Serving Pipeline

```bash
cd ../../../serving_pipeline
cp .env.example .env
# Sửa MODEL_URI trong .env thành: models:/logistic_regression_churn/1
docker compose up -d
```

---

## 🚑 Troubleshooting (Các lỗi đã xử lý)

| Lỗi | Nguyên nhân | Cách xử lý |
| :--- | :--- | :--- |
| `Permission denied (binlog.index)` | MySQL không có quyền ghi vào folder mount | `sudo chown -R 999:999 ./mysql_data` |
| `python: command not found` | Hệ thống chỉ nhận `python3` | Sửa `python` thành `python3` trong các file `.sh` |
| `\r: command not found` | File .sh bị dính định dạng Windows (CRLF) | `sed -i 's/\r$//' file.sh` |
| `Failed to download artifacts` | Sai Endpoint MinIO hoặc thiếu biến môi trường | `export MLFLOW_S3_ENDPOINT_URL=http://127.0.0.1:9000` |
| `Unexpected argument multi_class` | Scikit-learn phiên bản mới bỏ tham số này | Xóa `multi_class` trong file config `.yaml` |

