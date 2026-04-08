# Local Dense Retriever (Search-R1)

FastAPI 检索服务，供 Search-R1 生成时调用（`RETRIEVAL_URL` 默认 `http://127.0.0.1:8000/`）。

## 1. 准备数据和索引

**方式 A：使用 HuggingFace wiki-18**

```bash
# 下载索引分片和语料
python download.py --save_path /path/to/data
cd /path/to/data
# 合并索引分片（part_aa + part_ab -> e5_Flat.index）
cat part_aa part_ab > e5_Flat.index
# 解压语料
gunzip -k wiki-18.jsonl.gz
```

**方式 B：自建**

- 索引：FAISS 格式（如 `e5_Flat.index`）
- 语料：与索引对应的 JSONL，每行一个 JSON 文档（含 `contents` 等字段）

## 2. 安装依赖

```bash
cd examples/search-r1/local_dense_retriever
pip install -r requirements-retrieval.txt
```

- 有 GPU：已默认使用 `faiss-gpu`
- 仅 CPU：把 `requirements-retrieval.txt` 里改为 `faiss-cpu` 并注释掉 `faiss-gpu`

## 3. 启动服务

**直接运行（需先改脚本内或下方环境变量中的路径）：**

```bash
./run_retrieval_server.sh
```

**指定路径与参数：**

```bash
INDEX_PATH=/path/to/e5_Flat.index \
CORPUS_PATH=/path/to/wiki-18.jsonl \
TOPK=5 \
RETRIEVER_MODEL=intfloat/e5-base-v2 \
FAISS_GPU=1 \
./run_retrieval_server.sh
```

**或直接调用 Python：**

```bash
python retrieval_server.py \
  --index_path /path/to/e5_Flat.index \
  --corpus_path /path/to/wiki-18.jsonl \
  --topk 5 \
  --retriever_name e5 \
  --retriever_model intfloat/e5-base-v2 \
  --host 0.0.0.0 \
  --port 8000 \
  --faiss_gpu
```

服务监听 `http://0.0.0.0:8000`。

## 4. 调用接口

- **POST** `/retrieve`
- Body 示例：

```json
{
  "queries": ["What is Python?", "Tell me about neural networks."],
  "topk": 3,
  "return_scores": true
}
```

- 返回格式：`{"result": [[{"document": {...}, "score": ...}, ...], ...]}`

客户端可通过环境变量指定 URL：

```bash
export RETRIEVAL_URL=http://<server_ip>:8000/
```

## 5. 远程/隧道

在检索服务所在机器（如 A100）上启动服务后，若在另一台机器（如 A6000）上跑生成，可用 `ssh_tunnel.sh` 做端口转发，然后设置 `RETRIEVAL_URL=http://127.0.0.1:8001/`（或对应本地端口）。
