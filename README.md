# AI CUP 2026 太陽能板瑕疵檢測與根因分析 — TEAM_11104

最終提交檔的完整程式碼、設定、中間檔與模型權重。最終提交（Private Leaderboard 0.9086967，第 12 名）可以用本資料夾的程式與中間檔**逐位元重建**（sha256 `1612e567bd4e86a7bf3cdebd6bd3a53fa305eeaf68ca8cb3bb5034a87d7cbf1f`）。

## 1. 目錄

| 路徑 | 內容 |
|---|---|
| `src/` | 全部 Python 程式：資料前處理、訓練、推論、外框配方、熱斑選片、組裝（`src/make_final.py` 是組裝入口） |
| `scripts/` | 各模型家族的訓練＋測試集推論腳本、重現腳本；`scripts/outlines/` 是外框配方（多模型角點平均）的建檔腳本 |
| `configs/final.json` | 最終提交的完整設定（門檻、配方檔、選片清單、幾何校正參數） |
| `configs/stage1.json` | 只用 U-Net 的第一階段設定（產生 `outputs/final_cache.json`） |
| `outputs/final_cache.json` | 兩個 U-Net 在測試集的模組四邊形、瑕疵機率（組裝的基準，後面所有中間檔都以它的四邊形為索引） |
| `outputs/ir/` | 最終設定用到的中間檔：各模型家族的外框配方、偵測器推論、模組分類器機率、熱斑選片清單、裂痕根因族群 |
| `outputs/{scene_groups,folds,folds_groups}.json` | 訓練集的場景分組與交叉驗證折（避免同場景洩漏） |
| `pseudo*/` | 自製資料：測試影像的偽標籤（YOLO 格式）與交叉擬合的分半清單，見第 6.3 節 |
| `outputs/final_upload.json` | 最終上傳的提交檔（比對基準） |
| `requirements.txt`、`requirements-gpu.txt` | 組裝環境、訓練／偵測器推論環境的套件版本 |
| `colab_reproduce.ipynb` | Google Colab 筆記本：建立相同的環境並重現最終提交檔（第 5 節） |

模型權重與全部的中間推論檔太大，放在 GitHub Release（第 4 節）。

## 2. 環境與安裝

開發與測試環境：Ubuntu 24.04、Python 3.12.3。

```bash
# 組裝（第 3 節）只需要 CPU
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 訓練與偵測器推論（GPU，CUDA 12.6 wheel）
python3.12 -m venv .venv-yolo
.venv-yolo/bin/pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.9.0 torchvision==0.24.0
.venv-yolo/bin/pip install -r requirements-gpu.txt
```

訓練腳本固定用 `.venv/bin/python` 與 `.venv-yolo/bin/python`；訓練時讓 `.venv` 也指向 GPU 環境（例如 `ln -s .venv-yolo .venv`）。

## 3. 資料放置

```
9_16_train_set/train/{EO,IR}/{image,label}/        主辦單位訓練集
9_30_test_set/test/{EO,IR}/image/                  主辦單位測試集
9_30_test_set/test_images.csv
SolarDefectDataset_supplement/train_groups.csv     主辦單位補充資料（12 組場景）
external/InfraredSolarModules/InfraredSolarModules/  公開資料集（模組異常分類器）
external/PVF-10/                                   公開資料集（模組瑕疵型態分類器）
test_set -> 9_30_test_set                          訓練／推論腳本使用的路徑（建立連結即可）
```

## 4. 權重與中間檔下載

Release `v1.0`（35 個檔，約 50.2 GB）：

- `weights_*.tar`（33 個，共約 48.2 GB，307 個權重檔）：在本資料夾根目錄 `tar -xf` 即可，檔案會放到腳本預期的位置（`outputs/models/…`、`runs/<task>/outputs/yolo/runs/<run>/weights/…`、Hugging Face 格式的 `outputs/models/<name>/final/`、重排器 `outputs/models/hot_rerank/`）。每個檔案的路徑與 sha256 在 `weights_manifest.json`。
- `outputs_ir.tar.zst`（約 2.0 GB）：開發期間全部模型在測試集的推論輸出與外框配方（`outputs/ir/`，2,844 個檔），可以重跑 `scripts/outlines/` 的配方腳本。

```bash
bash scripts/download_weights.sh          # 下載並解開全部權重，逐檔核對 sha256
bash scripts/download_weights.sh unet     # 只下載名稱含 unet 的檔（兩個 U-Net，第 5 節 --unet 用）；不加參數的組裝不需要權重
bash scripts/download_weights.sh rerank   # 只下載重排器（第 6.5 節）
bash scripts/download_weights.sh dumps    # 只下載 outputs_ir.tar.zst
```

## 5. 只執行推論（產生提交檔）

```bash
bash scripts/reproduce_final.sh                                              # 從中間檔組裝（CPU）
PY=.venv-yolo/bin/python DEVICE=cuda:0 bash scripts/reproduce_final.sh --unet   # 先用 U-Net 權重重新推論全部測試影像
# -> outputs/final_submission.json，最後一行印出 identical to the final upload
```

| 方式 | 內容 | 實測時間 |
|---|---|---|
| 不加參數 | 讀 U-Net 結果 `outputs/final_cache.json` 與 `outputs/ir/` 的中間檔組裝，不需要權重 | CPU（Intel i7-13700）約 635 秒，最大常駐記憶體 6.6 GiB |
| `--unet` | 先以兩個 U-Net 權重推論 1,392 張測試影像，再組裝 | RTX 4060 Ti 1,036–1,053 秒（GPU 記憶體峰值 7.7 GB）；RTX A6000 1,458 秒 |

- 兩種方式產生的 `outputs/final_submission.json` 都與最終上傳的 `outputs/final_upload.json` 逐位元相同（兩種 GPU 都實測過）；若不同，腳本會接著用 `src/compare_submission.py` 印出逐類別的差異。
- 組裝依 `configs/final.json` 依序執行：場域判定、裂痕判定與重評、熱斑選片、拆合併框、多模型外框平均、幾何校正、根因文字，最後寫出提交檔。
- `--unet`：`outputs/ir/` 的中間檔以 U-Net 偵測到的模組（四邊形與順序）為索引，所以重新推論的結果先在每張影像內以 IoU 一對一對應回 `outputs/final_cache.json` 的模組，再使用重新推論得到的瑕疵分數（`src/make_final.py` 的 `align_to_index`，結束時印出對應統計）。

**Google Colab**：`colab_reproduce.ipynb` 在 Colab 的 CPU 執行階段以 `uv` 建立 Python 3.12.3 與 `requirements.txt` 的套件版本（不更動 Colab 內建的環境），放入主辦單位的測試集後執行 `scripts/reproduce_final.sh`。組裝的最大常駐記憶體 6.6 GiB，低於 Colab 免費版的約 12.7 GB；同一組安裝指令建立的環境在 12 GiB 記憶體上限下實測，輸出與最終上傳逐位元相同。筆記本另有選用的 GPU 段落（`--unet`）。

另一個可驗證的步驟：

```bash
bash scripts/rebuild_final_recipes.sh     # 從各家族的外框檔重建兩個最終新場域 IR 外框配方，與附上的檔案逐位元相同（約 2 分鐘）
```

## 6. 從訓練到提交檔

整個系統由 U-Net 決定「有哪些模組、哪些是瑕疵候選」，其他模型只負責把每個模組的外框畫得更準（外框配方），熱斑與裂痕另有選片步驟。以下依順序列出指令；每個步驟的輸出就是第 1 節 `outputs/ir/` 裡對應的中間檔。

### 6.1 資料前處理與 U-Net、模組分類器

```bash
DEVICE=cuda:0 bash scripts/train_unet_and_classifiers.sh
```

依序執行：場景分組（近似重複影像合併為一組）與 5 折交叉驗證 → U-Net（ResNet34 編碼器，EO 保留第 1 折、IR 保留第 0 折，60 epochs）→ 每個 U-Net 在保留折上選內部閾值 `t_inner` → InfraredSolarModules 模組異常分類器（ConvNeXt-Tiny）→ 舊場域熱斑分類器（5 折）→ 第一階段組裝產生 `outputs/final_cache.json` → 模組異常機率、場域對照、模組外觀嵌入與影像內稀有度。

`t_inner`（U-Net「內部」通道的切割門檻，決定相鄰模組怎麼分開）要依每個模型選：`src/tune_unet_threshold.py` 在保留折上掃描 0.5–0.995，取 (micro + macro) / 2 最高的值。附上的權重得到 EO 0.7、IR 0.9，就是 `configs/stage1.json` 與 `configs/final.json` 的 `unet.t_inner`；重新訓練的模型要把這兩個值改成腳本印出的值。

YOLO 格式的資料集：

```bash
.venv-yolo/bin/python src/yolo_prep.py --full                         # outputs/yolo/{EO,IR}_full（分割）
.venv-yolo/bin/python src/yolo_prep.py --mods IR --obb --folds outputs/folds_groups.json --held-fold 1 --full --name IR_obb_full
.venv-yolo/bin/python src/yolo_prep_tiles.py --held 1 --full --name EO_tiles_full          # EO 原解析度切塊 1024×1024
.venv-yolo/bin/python src/yolo_prep_tiles.py --obb --held 1 --full --name EO_obb_full
```

### 6.2 外框模型家族（訓練＋測試集推論）

每個腳本先訓練（已有檢查點就跳過），再對測試集做原圖、水平、垂直、水平垂直翻轉與多尺度推論，輸出到 `outputs/ir/`。

| 家族 | 腳本（範例） | 說明 |
|---|---|---|
| YOLO11m／11l／11x-seg，IR | `scripts/yolo_full_ir.sh`、`scripts/yolo_11l.sh`、`scripts/yolo_seeds.sh`、`scripts/yolo_seeds2.sh` | 全部訓練影像，1280，種子 0–6 |
| YOLO11l-seg，EO 切塊 | `scripts/yolo_eo_tiles.sh`、`scripts/yolo_eo_tiles_seeds.sh` | 1024 切塊，推論後接回整張 |
| YOLO11l-OBB | `scripts/yolo_obb.sh`、`scripts/yolo_obb_ir_seeds.sh` | 旋轉框直接回歸 |
| RT-DETR-L／X | `scripts/rtdetr_ir.sh`、`scripts/rtdetr_eo.sh` | 軸平行框 |
| Mask R-CNN（R50-FPN v1／v2） | `scripts/mrcnn_ir.sh`、`scripts/mrcnn_seeds.sh`、`scripts/mrcnn_eo.sh` | 兩階段遮罩 |
| 新場域風格化（YOLO11l／11x／26l-seg、YOLO11l-OBB、RT-DETR-L、Mask R-CNN） | `scripts/style_ir.sh`、`bash scripts/style_family.sh <GPU> rtdetr<種子>`／`obb<種子>`／`mrcnn` | 訓練影像逐模組套上新場域的亮度分布（`src/yolo_style_train.py`），測試影像不參與 |
| RT-DETR-L 多解析度（960–2240） | `scripts/rtdetr_style_scale.sh`、`scripts/rtdetr_style_scale2.sh` | 同上，換輸入解析度 |
| D-FINE-X、DEIMv2-X | `MODEL=… IMGSZ=… bash scripts/dfine_family.sh <名稱> <GPU>`（`scripts/dfine_tta.sh`、`scripts/dfine_old_infer.sh` 做多尺度與舊場域推論） | Hugging Face transformers，風格化，1280–3200 |
| SAM 2.1（零樣本） | `.venv-yolo/bin/python src/sam_test_quads.py --mods IR --out outputs/ir/sam_quads_test_IR.json` | 以 U-Net 框提示重畫舊場域 IR 模組 |
| U-Net 翻轉 TTA、四邊擬合 | `scripts/tta_variants.sh`、`scripts/lines_test.sh`、`scripts/lines_test_eo.sh` | |
| 拆合併框用的 YOLO 與遠景平均 | `scripts/yolo_full_ir2.sh`、`scripts/far_yolo1920.sh`、`scripts/hr_boxes.sh`、`scripts/boxes_run.sh` | `configs/final.json` 的 `yolo_split` |

D-FINE-X 的設定（最終配方用到的七個）：

```bash
MODEL=ustc-community/dfine-xlarge-obj2coco IMGSZ=1280 BATCH=4 SEED=0 bash scripts/dfine_family.sh dfine_style_x 0   # SEED=1、2 另外兩個
MODEL=ustc-community/dfine-xlarge-obj2coco IMGSZ=1920 BATCH=2 EPOCHS=40 bash scripts/dfine_family.sh dfine_style_x1920 0
MODEL=ustc-community/dfine-xlarge-obj2coco IMGSZ=2240 BATCH=2 EPOCHS=30 bash scripts/dfine_family.sh dfine_style_x2240 0
MODEL=ustc-community/dfine-xlarge-obj2coco IMGSZ=2560 BATCH=1 EPOCHS=30 bash scripts/dfine_family.sh dfine_style_x2560 0
MODEL=ustc-community/dfine-xlarge-obj2coco IMGSZ=3200 BATCH=1 EPOCHS=30 bash scripts/dfine_family.sh dfine_style_x3200 0
MODEL=alessioarcara/deimv2-deimv2_dinov3_x_coco IMGSZ=1600 BATCH=4 bash scripts/dfine_family.sh deimv2_style_x1600 0
```

### 6.3 偽標籤自訓練（測試影像，無人工標註）

```bash
python src/make_ir_pseudo.py --site new --names a,b --seed 0 --sub <當時的最佳提交檔> --out pseudo     # 第 1 輪
python src/make_ir_pseudo.py --site new --names c,d --seed 1 --sub <當時的最佳提交檔> --out pseudo     # 第 2 輪
python src/make_ir_pseudo.py --site new --halves-from pseudo --twin-iou 0.5 --sub <當時的最佳提交檔> --out pseudo_r3   # 第 3 輪
M=11x WEIGHTS=yolo11x-seg.pt BATCH=1 bash scripts/pseudo_ir.sh a 0                 # 兩半各訓練一個模型
M=11x WEIGHTS=yolo11x-seg.pt BATCH=1 bash scripts/pseudo_ir.sh b 0
python src/merge_pseudo.py --model 11x --names a,b --tag x                         # 每張影像取「沒看過它」的那個模型
```

同樣的做法用在 YOLO26x-seg、YOLO11l-seg 1920、YOLO11x／26x 偵測版（`DETECT=1`）、YOLO11l-OBB（`scripts/pseudo_obb_ir.sh`）、RT-DETR-L／X（`scripts/pseudo_rtdetr.sh`）、Mask R-CNN（`scripts/pseudo_mrcnn.sh`），以及新場域 EO（`src/make_eo_pseudo.py` → `scripts/pseudo_yolo_eo.sh`、`scripts/pseudo_obb_eo.sh`、`scripts/pseudo_mrcnn_eo.sh`、`scripts/pseudo_rtdetr_eo.sh`）。本資料夾附上實際用過的偽標籤：`pseudo/`（IR 第 1、2 輪與舊場域）、`pseudo_r3/`（IR 第 3 輪）、`pseudo_eo/`、`pseudo_eo_r2/`（EO 兩輪；切塊影像由 `src/make_eo_pseudo.py` 從測試影像重新產生）。

### 6.4 外框配方

各家族的推論輸出先對齊翻轉結果（`src/align_flips.py`）、比對到 U-Net 的四邊形（`src/ens_indexed.py`），再以 `src/build_avg_test.py` 做加權角點平均（成員重複的份數就是權重）。`scripts/outlines/build_*.sh` 依日期順序建立 `configs/final.json` 的 `tta_quads` 用到的配方檔，後面的配方以前面的為基礎；`scripts/rebuild_final_recipes.sh` 重建其中最後兩個（新場域 IR 熱斑與 solar_panel）。

### 6.5 熱斑與裂痕選片清單

重排器（新場域熱斑標記的重新排序，報告第貳節六之（五））的 14 個成員：

```bash
P=.venv-yolo/bin/python; R="--hold -1 --dann 0 --save-dir outputs/models/hot_rerank"
$P src/hot_rerank.py extract                                                          # 訓練集與新場域測試影像的模組裁切
$P src/hot_rerank.py train $R --model facebook/dinov2-base  --seed 0 --tag n          # n1–n4：--seed 1–4 --tag n1–n4
$P src/hot_rerank.py train $R --model facebook/dinov2-large --seed 0 --tag Ln         # Ln1–Ln4：--seed 1–4
$P src/hot_rerank.py train $R --model facebook/convnextv2-large-22k-224 --lr 3e-5 --seed 0 --tag Cn
$P src/hot_rerank.py train $R --model facebook/convnextv2-large-22k-224 --lr 3e-5 --variants 1 --seed 1 --tag Cn1   # Cn2、Cn3 同上；使用 Cn<k>s（最後三輪平均）
$P src/hot_rerank.py score $R --model facebook/dinov2-base --tag n                    # 用 Release 的權重重新產生分數檔（不重新訓練；Cn1–Cn3 加 --variants 1 --epochs 8）
```

分數檔寫到 `outputs/ir/hot_rerank/scores_<tag>_h-1.json`，再由 `src/rerank_drop_list.py`、`src/rerank_posterior.py` 合成清單（`outputs/ir/llp_hotspot_rerank_*.json`，每個清單的 `_how` 欄位記錄成員與參數）。最終提交用的是開發期間的原始分數（在 `outputs_ir.tar.zst`）；Release 的重排器權重是以相同設定重新訓練的（原始權重當時沒有保存），差異見第 8 節。

`configs/final.json` 的 `hotspot` 段落列出的清單（`outputs/ir/llp_hotspot_*.json`、`twins_*.json`、`siblings_*.json`、`old_hot_groups.json`、`band_old.json`、`crack_siblings.json`、`crack_reason_groups.json`）由下列程式產生：`src/llp_hotspot.py`（以 Public Leaderboard 上的分組量測學習每片模組的熱斑機率）、`src/module_views.py` → `src/view_share_lists.py`、`src/view_direct_lists.py`（跨視角一致性）、`src/white_dot_lists.py`、`src/pvf_healthy_lists.py`、`src/hot_rerank.py` → `src/rerank_posterior.py`、`src/old_hot_groups.py`、`src/band_modules.py`、`src/crack_sibling.py`、`src/crack_reason_groups.py`。其中以 Leaderboard 分數量測的部分需要當時的上傳檔，這些清單以固定參數的形式附在 `outputs/ir/`。

### 6.6 組裝

```bash
bash scripts/reproduce_final.sh
```

## 7. 預期輸出

- `outputs/final_submission.json`：比賽格式的提交檔（3 類別：crack、hotspot、solar_panel；每個框附四點座標與根因文字），sha256 與最終上傳相同。
- `scripts/rebuild_final_recipes.sh`：`outputs/rebuild/` 下兩個配方檔，與 `outputs/ir/` 的檔案逐位元相同。

## 8. 硬體、時間與可重現性

| 項目 | 規格／時間 |
|---|---|
| 訓練 | NVIDIA RTX A6000 48 GB（6 vCPU、24 GB RAM）為主；部分在 RTX 4060 Ti 16 GB ×2（Intel i7-13700、125 GB RAM）、RTX 3090 24 GB；兩個早期模型在雲端租用的 RTX 5090 32 GB（24 vCPU，53／117 GB RAM） |
| 組裝（第 5 節，不加參數） | CPU 約 635 秒；最大常駐記憶體 6.6 GiB（12 GiB 記憶體上限下實測） |
| U-Net 推論（1,392 張，含逐張後處理） | RTX 4060 Ti 418 秒（每張 0.30 秒）；GPU 記憶體峰值 7.7 GB（nvidia-smi） |
| D-FINE-X 推論（新場域 IR 200 張） | 1280：每張 0.12 秒、約 1.0 GB；3200：每張 0.71 秒、約 3.8 GB（RTX 4060 Ti） |
| U-Net 訓練（60 epochs，RTX 4060 Ti） | EO 1,826 秒、IR 837 秒；GPU 記憶體峰值 3.5／3.3 GB |
| 分類器訓練（RTX 4060 Ti） | InfraredSolarModules 448 秒、舊場域熱斑 5 折 697 秒、PVF-10 216 秒 |
| 重排器（每個成員 8 epochs） | DINOv2-B 616–632 秒、DINOv2-L 935–1,300 秒、ConvNeXt V2-L 1,433–3,289 秒 |
| 外框與偽標籤家族 | YOLO 每次中位數 3.5 小時；RT-DETR 2.3–8.3 小時；D-FINE-X／DEIMv2-X 4.1–10.4 小時；Mask R-CNN 每個 90–110 分鐘（A6000）；有時間紀錄的 108 次合計 487 小時 |

- **亂數種子**：每個訓練腳本都有 `--seed`／`SEED`（預設 0），多種子家族用 0–7。
- **框架版本**：9–10 月的訓練（RTX 4060 Ti 與雲端 RTX 5090，含兩個 U-Net）用 PyTorch 2.11.0+cu128、torchvision 0.26.0（雲端 RTX 5090 上是租用映像內建的 Python 3.10.12，其餘都是 Python 3.12.3）；RTX A6000 容器在 11/18 以前用 NGC PyTorch 25.10 內建的 PyTorch 2.9.0a0（CUDA 13.0），之後與本資料夾的 `requirements-gpu.txt`（PyTorch 2.9.0+cu126）相同。推論與組裝的逐位元重建以本資料夾的環境驗證。
- **逐位元重現**的範圍是「中間檔 → 提交檔」、「U-Net 權重 → 提交檔」（`--unet`，RTX 4060 Ti 與 RTX A6000 都實測）與「各家族外框檔 → 最終配方」。
- GPU 上重跑模型推論會有浮點差異：D-FINE-X 在 RTX 4060 Ti 重跑、與當初 A6000 的推論檔相比，框的 IoU 中位數 1.0、99.96% 的框 IoU > 0.99，框數差 ±4（門檻邊緣的低信心框）。`--unet` 重新推論的 U-Net 四邊形與快取不一定逐點相同，所以先以 IoU 對應回快取的模組索引（第 5 節）。
- 重新訓練的模型會因 cuDNN 非決定性、資料載入順序與種子而不同：多種子外框家族之間框的 IoU 約 0.98–0.99。U-Net 以第 6.1 節的設定重新訓練（RTX 4060 Ti），在保留折上以各自選出的 `t_inner` 比較 micro F1：EO 原模型 0.952、重訓 0.952／0.951（兩個種子）；IR 原模型 0.830、重訓 0.746–0.816（三個種子；熱斑 F1 0.73 → 0.50–0.59）。IR 原模型是以開發初期的資料載入程式訓練的（之後改成先裁切再縮放、每個 worker 各自設定亂數種子），無法重現同一個亂數序列，IR 的結果也隨種子變化較大；最終提交使用 Release 中的原始權重。
- 重排器以相同設定重新訓練：ConvNeXt V2 成員在 RTX A6000 上的分數與原本逐位元相同；DINOv2 成員與原分數的 Spearman 相關 0.59–0.77（原本不同種子之間為 0.55–0.77）。
- 最早的 IR YOLO11x-seg 與 Mask R-CNN v2 各一個在租用的 RTX 5090 上訓練，權重沒有保存；Release 附以相同設定重新訓練的模型（`runs/segment/outputs/yolo/runs/IR_11x_plain_s0/`、`outputs/models/mrcnn_v2_r1_full.pt`），最終提交使用的原本推論輸出保留在 `outputs_ir.tar.zst`（`yolo_quads_test_raw_11x.json`、`mrcnn_quads_test_IR.json`；後者也在 `outputs/ir/`）。

## 9. 外部資源

預訓練權重：timm ResNet34、ConvNeXt-Tiny（ImageNet）；Ultralytics YOLO11m／l／x、YOLO26l／x、YOLO11l-OBB、RT-DETR-L／X（COCO）；D-FINE-X（Objects365 → COCO，`ustc-community/dfine-xlarge-obj2coco`）；DEIMv2-X（DINOv3）；torchvision Mask R-CNN R50-FPN v1／v2（COCO）；SAM 2.1-L；DINOv2、ConvNeXt V2（重排序器）。公開資料集：InfraredSolarModules、PVF-10。詳細來源與授權見報告第捌節。
