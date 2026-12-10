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
| `pseudo*/` | 自製資料：測試影像的偽標籤（YOLO 格式）與交叉擬合的分半清單，見第 6.4 節 |
| `requirements.txt`、`requirements-gpu.txt` | 組裝環境、訓練／偵測器推論環境的套件版本 |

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

Release `v1.0`：

- `weights_*.tar`（24 個，共約 32 GB）：在本資料夾根目錄 `tar -xf` 即可，檔案會放到腳本預期的位置（`outputs/models/…`、`runs/<task>/outputs/yolo/runs/<run>/weights/…`、Hugging Face 格式的 `outputs/models/<name>/final/`）。每個檔案的 sha256 在 `weights_manifest.json`。
- `outputs_ir.tar.zst`（約 2.0 GB）：開發期間全部模型在測試集的推論輸出與外框配方（`outputs/ir/`，2,844 個檔），可以重跑 `scripts/outlines/` 的配方腳本。

```bash
bash scripts/download_weights.sh          # 下載並解開全部權重
bash scripts/download_weights.sh unet     # 只要 U-Net（組裝第 3 節不需要權重）
```

## 5. 只執行推論（產生提交檔）

```bash
bash scripts/reproduce_final.sh
# -> outputs/final_submission.json，最後一行印出 identical to the final upload
```

- 讀 `outputs/final_cache.json`（U-Net 結果）與 `outputs/ir/` 的中間檔，依 `configs/final.json` 依序執行：場域判定、裂痕判定與重評、熱斑選片、拆合併框、多模型外框平均、幾何校正、根因文字，最後寫出提交檔。
- CPU 即可，不需要權重；Intel i7-13700 約 4–10 分鐘（依機器負載）。

另外兩個可驗證的步驟：

```bash
bash scripts/rebuild_final_recipes.sh     # 從各家族的外框檔重建兩個最終新場域 IR 外框配方，與附上的檔案逐位元相同（約 2 分鐘）
DEVICE=cuda:0 bash scripts/reproduce_final.sh --unet   # 先用權重重跑 U-Net（見第 8 節的說明）
```

## 6. 從訓練到提交檔

整個系統由 U-Net 決定「有哪些模組、哪些是瑕疵候選」，其他模型只負責把每個模組的外框畫得更準（外框配方），熱斑與裂痕另有選片步驟。以下依順序列出指令；每個步驟的輸出就是第 1 節 `outputs/ir/` 裡對應的中間檔。

### 6.1 資料前處理與 U-Net、模組分類器

```bash
DEVICE=cuda:0 bash scripts/train_unet_and_classifiers.sh
```

依序執行：場景分組（近似重複影像合併為一組）與 5 折交叉驗證 → U-Net（ResNet34 編碼器，EO 保留第 1 折、IR 保留第 0 折，60 epochs）→ InfraredSolarModules 模組異常分類器（ConvNeXt-Tiny）→ 舊場域熱斑分類器（5 折）→ 第一階段組裝產生 `outputs/final_cache.json` → 模組異常機率、場域對照、模組外觀嵌入與影像內稀有度。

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
| 訓練 | NVIDIA RTX A6000 48 GB（6 vCPU、24 GB RAM）；部分模型在 RTX 4060 Ti 16 GB ×2（Intel i7-13700、125 GB RAM） |
| 組裝（第 5 節） | CPU，約 4–10 分鐘；記憶體約 3 GB |
| U-Net 推論（1,392 張，含逐張後處理） | RTX 4060 Ti 418 秒（每張 0.30 秒）；GPU 記憶體峰值 7.7 GB（nvidia-smi） |
| D-FINE-X 推論（新場域 IR 200 張） | 1280：每張 0.12 秒、約 1.0 GB；3200：每張 0.71 秒、約 3.8 GB（RTX 4060 Ti） |
| 單一模型訓練 | U-Net 約 1–2 小時；YOLO／RT-DETR 1.5–8 小時；D-FINE-X 4–10 小時（A6000） |

- **亂數種子**：每個訓練腳本都有 `--seed`／`SEED`（預設 0），表格裡的多種子家族用 0–7。
- **逐位元重現**的範圍是「中間檔 → 提交檔」與「各家族外框檔 → 最終配方」。GPU 上重跑模型推論會有浮點差異：D-FINE-X 在 RTX 4060 Ti 重跑、與當初 A6000 的推論檔相比，框的 IoU 中位數 1.0、99.96% 的框 IoU > 0.99，框數差 ±4（門檻邊緣的低信心框）。
- 中間檔以 `outputs/final_cache.json` 裡 U-Net 四邊形的座標為索引。在 RTX 4060 Ti（torch 2.9.0+cu126）重跑 U-Net：84% 的四邊形與快取完全相同，99% 差 ≤ 1 px，約 1.3% 在門檻邊緣切得不同；座標只要有一點差異，下游清單就對不上（`--unet` 會在熱斑步驟停下），所以從權重重跑時要依第 6 節把下游中間檔全部重建。
- 重新訓練的模型會因 cuDNN 非決定性與資料載入順序而不同；多種子家族之間的外框 IoU 約 0.98–0.99（同架構不同種子）。

## 9. 外部資源

預訓練權重：timm ResNet34、ConvNeXt-Tiny（ImageNet）；Ultralytics YOLO11m／l／x、YOLO26l／x、YOLO11l-OBB、RT-DETR-L／X（COCO）；D-FINE-X（Objects365 → COCO，`ustc-community/dfine-xlarge-obj2coco`）；DEIMv2-X（DINOv3）；torchvision Mask R-CNN R50-FPN v1／v2（COCO）；SAM 2.1-L；DINOv2、ConvNeXt V2（重排序器）。公開資料集：InfraredSolarModules、PVF-10。詳細來源與授權見報告第捌節。
