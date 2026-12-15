# Frozen DINOv3 Features for Bone Tumor Segmentation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/masterth21/bone-tumor-seg-dinov3/blob/main/notebooks/BoneTumorSeg_DINOv3.ipynb)

Bài tập lớn môn Thị giác máy tính: phân đoạn u xương trên ảnh X-quang (dataset **BTXRD**) bằng encoder **đóng băng**, chỉ huấn luyện neck + decoder.
So sánh 3 encoder dùng chung một decoder kiểu U-Net: **ResNet34** (ImageNet), **DINOv2 ViT-S/14** và **DINOv3 ViT-S/16** (tự giám sát).

![Kiến trúc](figures/architecture.png)

## Cấu trúc thư mục

```
.
├── notebooks/
│   └── BoneTumorSeg_DINOv3.ipynb   # toàn bộ code, chạy trên Google Colab
├── results/
│   ├── results_summary.csv         # kết quả mọi thí nghiệm (test set)
│   └── results_summary.xlsx
├── figures/
│   ├── architecture.png            # sơ đồ kiến trúc
│   ├── encoders.png                # cấu trúc ResNet34 và ViT-S
│   ├── neck_decoder.png            # chi tiết neck + decoder
│   └── results_dice.png            # biểu đồ Test Dice
├── docs/
│   └── BaoCao_BTL.docx             # báo cáo
├── requirements.txt
├── LICENSE
└── README.md
```

Repo **không** chứa dữ liệu BTXRD, checkpoint hay token. Khi chạy, notebook ghi kết quả vào Google Drive tại `MyDrive/BTL_DINOv3/<RUN_TAG>/`:

```
checkpoints/   # trọng số neck + decoder tốt nhất của từng thí nghiệm
logs/          # log từng epoch và metric từng ảnh test
results/       # <tên thí nghiệm>.json
figures/       # samples, learning_curves, tradeoff, qualitative, failure_cases, pca_features
split.csv      # danh sách train/val/test (để tái lập)
results_summary.csv / .xlsx
```

## Phương pháp

- **Encoder (đóng băng):** ResNet34 lấy 4 stage (stride 4–32). ViT lấy patch token ở 4 block cách đều, bỏ CLS/register token.
- **Neck:** conv1×1 + BN + ReLU về [64, 128, 256, 512] kênh, nội suy về stride 4/8/16/32 (simple feature pyramid).
- **Decoder:** U-Net (upsample + skip + 2×Conv-BN-ReLU), ra 1 kênh logit.
- **Loss:** BCE + Dice. **Metric:** Dice, IoU, Precision, Recall (trung bình theo ảnh), FPS, số tham số.
- **Dữ liệu:** bộ chia có sẵn `BTXRD_v2/Split_full` (70/15/15), chỉ giữ 1.867 ảnh có u (1.307/280/280). Ảnh bình thường không dùng vì Dice không có ý nghĩa trên ảnh không có u.
- **Mặc định:** ảnh 384×384, batch 8, AdamW lr 1e-3, cosine, 30 epoch, early stopping 8, seed 42.
- Số tham số train được: khoảng **3,5M** cho mọi encoder đóng băng (so với 24,8M khi fine-tune ResNet34).

Hình chi tiết từng lớp: [encoder](figures/encoders.png) và [neck + decoder](figures/neck_decoder.png). Công thức loss (BCE, Dice, Focal) viết đầy đủ ở mục 3.4 của [báo cáo](docs/BaoCao_BTL.docx).

## Cách chạy (Google Colab)

1. Bấm nút **Open in Colab** ở trên (hoặc mở `notebooks/BoneTumorSeg_DINOv3.ipynb` trong Colab). Chọn **Runtime → Change runtime type → T4 GPU**.
2. **Token Hugging Face** (DINOv3 là model gated):
   - Vào https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m, bấm **Agree** để xin quyền truy cập.
   - Tạo token loại *Read* ở https://huggingface.co/settings/tokens.
   - Trong Colab, mở biểu tượng chìa khoá (**Secrets**) bên trái, thêm secret tên `HF_TOKEN`, bật quyền cho notebook.
   - Không dán token trực tiếp vào code.
3. **Dữ liệu** (mục 2 của notebook, biến `DATA_SOURCE`):
   - `'drive'` (mặc định): đặt dữ liệu trên Google Drive rồi sửa `DRIVE_DATA_PATH`, ví dụ `/content/drive/MyDrive/BTXRD_v2/Split_full`. Thư mục có thể là bản đã chia sẵn (`train/ val/ test/`, mỗi thư mục có `images/` và `masks/`) hoặc bản gốc (ảnh + JSON LabelMe + `dataset.xlsx`), cũng có thể là file `.zip`. Nếu file metadata nằm ngoài thư mục đó thì điền `META_FILE`.
   - `'figshare'`: tự tải bản gốc từ [figshare](https://figshare.com/articles/dataset/A_Radiograph_Dataset_for_the_Classification_Localization_and_Segmentation_of_Primary_Bone_Tumors/27865398) (vài GB).
   - `'hf'`: dùng bản mirror `MedOtter/BTXRD` trên Hugging Face.
4. **Runtime → Run all.** Notebook train, đánh giá rồi in các bảng ở mục 9 và vẽ hình ở mục 10.
5. Nếu Colab ngắt giữa chừng, chạy lại *Run all*: thí nghiệm nào đã có `results/<tên>.json` sẽ được bỏ qua.

Chọn nhóm ablation bằng biến `RUN_GROUPS` ở mục 8 (`lr`, `loss`, `layers`, `tokens`, `size`, `normal`).
Muốn giữ kết quả các lần chạy tách biệt thì đổi `RUN_TAG` ở mục 1.

Chạy cục bộ (có GPU) cũng được: `pip install -r requirements.txt`, đặt biến môi trường `HF_TOKEN`, rồi mở notebook bằng Jupyter. Kết quả khi đó ghi vào `./BTL_DINOv3/`.

## Kết quả

Đo trên tập test, Dice/IoU trung bình theo ảnh. GPU: Colab T4. Đầy đủ các cột ở [`results/results_summary.csv`](results/results_summary.csv).

### So sánh encoder

| Thí nghiệm | Encoder | Đóng băng | Tham số train (M) | Dice | IoU | Precision | Recall | Dice u lành | Dice u ác | FPS |
|---|---|:-:|--:|--:|--:|--:|--:|--:|--:|--:|
| E0 | ResNet34 (fine-tune) | ✗ | 24,77 | 0,601 | 0,500 | 0,580 | 0,724 | 0,557 | **0,797** | 86,6 |
| E1 | ResNet34 | ✓ | 3,48 | 0,566 | 0,461 | 0,633 | 0,591 | 0,547 | 0,653 | 84,5 |
| E2 | DINOv2 ViT-S/14 | ✓ | 3,50 | **0,603** | 0,488 | 0,625 | 0,648 | **0,565** | 0,776 | 46,2 |
| E3 | DINOv3 ViT-S/16 | ✓ | 3,50 | 0,579 | 0,464 | 0,591 | 0,653 | 0,544 | 0,735 | 51,4 |

Khi đóng băng encoder, cả DINOv2 và DINOv3 đều hơn ResNet34 (0,603 và 0,579 so với 0,566) và DINOv2 bằng ResNet34 fine-tune toàn bộ dù chỉ train khoảng 1/7 số tham số. Đổi lại, ViT chạy chậm hơn ResNet34 gần 2 lần.

![Test Dice](figures/results_dice.png)

### Ablation (encoder DINOv3 ViT-S/16 đóng băng, mốc E3)

Mỗi cấu hình được chạy hai lần. Bảng ghi Dice của lần 1 (`results/results_summary.csv`); lần 2 là output đang lưu trong notebook. Δ tính theo điểm %, so với mốc của chính lần chạy đó (lần 1: E3 = 0,579; lần 2: E3 = 0,594).

| Nhóm | Thí nghiệm | Thay đổi | Dice (lần 1) | Δ lần 1 | Δ lần 2 |
|---|---|---|--:|--:|--:|
| Learning rate | A1 | lr 1e-4 | 0,539 | −4,0 | −5,8 |
| | A1 | lr 3e-3 | 0,600 | +2,1 | −1,8 |
| Loss | A2 | BCE | 0,501 | −7,8 | −8,5 |
| | A2 | Dice | 0,558 | −2,1 | −2,6 |
| | A2 | Focal + Dice | 0,597 | +1,9 | −0,9 |
| Tầng đặc trưng | A3 | chỉ tầng cuối (DINOv3) | 0,514 | −6,5 | −8,5 |
| | A3 | chỉ tầng cuối (DINOv2, so với E2) | 0,549 | −5,4 | −5,5 |
| Số token | A4 | 256 px (256 token) | 0,524 | −5,5 | −7,2 |
| | A4 | 512 px (1.024 token) | 0,615 | +3,6 | +0,7 |

Nhận xét nhanh:
- Ba yếu tố cho kết quả giống nhau ở cả hai lần chạy: dùng đặc trưng nhiều tầng (chỉ tầng cuối mất 5,4–8,5 điểm), có thành phần Dice trong loss (BCE thuần mất 7,8–8,5 điểm) và đủ số token (ảnh 256 mất 5,5–7,2 điểm).
- lr 1e-4 kém ở cả hai lần vì chưa hội tụ sau 30 epoch.
- Các thay đổi còn lại cho chênh lệch nhỏ hoặc không ổn định: lr 3e-3 và Focal + Dice đổi dấu giữa hai lần, Dice thuần kém mốc 2–3 điểm. Cùng một cấu hình chạy lại đã lệch tới 2,4 điểm, nên chưa kết luận được từ các chênh lệch nhỏ này. Ảnh 512 tốt hơn ở cả hai lần nhưng mức tăng không ổn định (+3,6 và +0,7), trong khi train lâu gấp 2 lần (18,8 so với 9,3 phút) và tốc độ suy luận còn khoảng một nửa (27 so với 51 ảnh/s).
- A5 (ViT-B) chưa chạy vì giới hạn GPU. Dòng A6 (thêm ảnh bình thường) trong `results_summary.csv` không được dùng: tập test của lần chạy đó vẫn chỉ có 280 ảnh u và thời gian train không đổi, tức ảnh bình thường thực tế chưa được thêm vào.

Phân tích chi tiết (failure cases, PCA đặc trưng DINOv2 và DINOv3, trade-off) nằm trong [báo cáo](docs/BaoCao_BTL.docx) và mục 10 của notebook.

## Tái lập

- Seed 42. Danh sách chia tập lưu ở `split.csv`, cấu hình từng thí nghiệm lưu trong `results/<tên>.json`.
- Cần `transformers >= 4.56` để có DINOv3.

## Trích dẫn

```bibtex
@article{simeoni2025dinov3,
  title   = {{DINOv3}},
  author  = {Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and others},
  journal = {arXiv preprint arXiv:2508.10104},
  year    = {2025}
}

@article{oquab2023dinov2,
  title   = {{DINOv2}: Learning Robust Visual Features without Supervision},
  author  = {Oquab, Maxime and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and others},
  journal = {arXiv preprint arXiv:2304.07193},
  year    = {2023}
}

@article{yao2025btxrd,
  title   = {A Radiograph Dataset for the Classification, Localization, and Segmentation of Primary Bone Tumors},
  author  = {Yao, Shunhan and Huang, Yuanxiang and Wang, Xiaoyu and others},
  journal = {Scientific Data},
  year    = {2025},
  doi     = {10.1038/s41597-024-04311-y}
}
```

- DINOv3: https://github.com/facebookresearch/dinov3
- Dataset BTXRD: https://figshare.com/articles/dataset/A_Radiograph_Dataset_for_the_Classification_Localization_and_Segmentation_of_Primary_Bone_Tumors/27865398

## Giấy phép

Code phát hành theo [MIT License](LICENSE). Trọng số DINOv3 tuân theo giấy phép DINOv3 của Meta; dữ liệu BTXRD tuân theo giấy phép ghi trên trang figshare của dataset.
