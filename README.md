# HEROS: Hierarchical Semantic Forest with Hyperbolic Multi-view Salience-aware Aggregation Network for Text-3D Heritage Retrieval

<!-- Add the final author list here. -->

[![Paper](https://img.shields.io/badge/Paper-Coming%20Soon-b31b1b.svg)](#)

![Model Architecture](framework.png)

## Introduction

With increasing attention to cultural heritage preservation, text-3D retrieval for cultural relics scenarios has become increasingly important. Prior Euclidean methods suffer from embedding crowding under polynomial volume, motivating hyperbolic Lorentz spaces whose exponential capacity naturally accommodates tree-like hierarchies. However, several major challenges remain in existing hyperbolic methods.

First, they still struggle to represent complex and heterogeneous semantic hierarchies, particularly within a single Lorentz space. Moreover, uniformly distance-based optimization may over-align nodes across different hierarchies, resulting in degenerate tree geometries. Second, they fail to adequately distinguish local semantic salience, causing redundant and noisy local features to contaminate the global representations.

To address these issues, we propose a hierarchical semantic forest with hyperbolic multi-view salience-aware aggregation (HEROS) for text-3D retrieval. HEROS splits text and 3D into multiple branches and maps them into a set of Lorentz semantic trees, allowing different hierarchical relations to be modeled in relatively independent hyperbolic subspaces and alleviating semantic coupling. In addition, we introduce a multi-view salience-aware aggregation, which assesses local salience from local specificity, intra-modality consistency and cross-modality relevance. Moreover, to prevent over-minimization of Lorentzian distance from breaking hierarchies, we develop a relation-specific optimizer by tailoring the metric for different semantic relations. Experiments on T3DR-HIT v1 and v2 show that HEROS consistently outperforms representative baselines, demonstrating its effectiveness for text-3D heritage retrieval. 

## Download data

- **Elephant data**: [Download from Baidu Pan](https://pan.baidu.com/s/1-o2vL31edNENh8lVUKQ0nA?pwd=kc6w) (extraction code: `kc6w`).
- **Setup**: After downloading, please unzip and place the contents (`Elephant` folder) into the `./data/` directory.

The training and inference scripts expect the following pre-extracted features:

```text
feature/
└── Elephant/
    ├── train/
    │   ├── txt_features_CLIP.pt
    │   ├── txt_masks_CLIP.pt
    │   └── pc_features_DGCNN.pt
    └── test/
        ├── txt_features_CLIP.pt
        ├── txt_masks_CLIP.pt
        └── pc_features_DGCNN.pt

save/
├── Elephant_link_train.json
└── Elephant_link_test.json
```

## Requirements

```bash
pip install -r requirements.txt
```

## Train

The training process consists of two main steps: feature extraction and retrieval-model training.

### Step 1: Feature Extraction

First, preprocess the raw text and point-cloud data into CLIP and DGCNN feature files. The preprocessing pipeline should generate the feature and link files listed above.

An example command is:

```bash
python get_feature_link_Elephant.py \
    --base_data_dir ./data/Elephant \
    --pc_model DGCNN \
    --txt_model CLIP \
    --num_points 10000
```

### Step 2: Training the Retrieval Model

Before running the provided shell script, update `GPU_ID`, `PROJECT_DIR`, and `PYTHON_BIN` in `run_HEROS.sh` according to your environment.

```bash
bash run_HEROS.sh
```

Alternatively, run the training script directly:

```bash
python train_rsum.py \
    --exp_name ele_HEROS_epoch15 \
    --save_model_path ./best_model/ele_HEROS_epoch15/best_ele_HEROS_epoch15.pth \
    --checkpoint_path ./checkpoint/ele_HEROS_epoch15/ckpt_ele_HEROS_epoch15.pth \
    --train_txt_path ./feature/Elephant/train/txt_features_CLIP.pt \
    --train_txt_mask_path ./feature/Elephant/train/txt_masks_CLIP.pt \
    --train_cld_path ./feature/Elephant/train/pc_features_DGCNN.pt \
    --train_link_path ./save/Elephant_link_train.json \
    --test_txt_path ./feature/Elephant/test/txt_features_CLIP.pt \
    --test_txt_mask_path ./feature/Elephant/test/txt_masks_CLIP.pt \
    --test_cld_path ./feature/Elephant/test/pc_features_DGCNN.pt \
    --test_link_path ./save/Elephant_link_test.json \
    --d_txt 512 \
    --d_pcd 512 \
    --d_model 512 \
    --batch_size 128 \
    --num_epochs 15 \
    --learning_rate 0.001 \
    --warmup_ratio 0.1 \
    --nhead 64 \
    --num_layers 6 \
    --dropout 0.1 \
    --hyperbolic_c 1.0 \
    --loss_temp 0.07 \
    --loss_lambda 0.2 \
    --loss_global_local_lambda 0.5 \
    --loss_intra_lambda 0.5 \
    --loss_rel_lambda 0.5 \
    --loss_entail_alpha 0.1 \
    --loss_eta_inter 1.0 \
    --loss_eta_intra 1.2 \
    --loss_global_local_temp 0.07 \
    --num_factors 32 \
    --tau_anchor 0.5 \
    --sigma_radial 1.0 \
    --lambda_radial 1.0 \
    --lambda_reliability_intra 1.0 \
    --lambda_reliability_cross 0.5 \
    --outward_q 2.0 \
    --product_metric l1
```

The model uses the mean of the K tree-wise Lorentz distances and exterior angles.
The historical 280.96 RSum checkpoint used L2 fusion, so this command does not
reproduce that checkpoint's score.

The model with the best bidirectional RSum is saved as:

```text
best_model/<EXP_NAME>/best_<EXP_NAME>_total_rsum.pth
```

## Inference

Before running the provided shell script, update `GPU_ID`, `PROJECT_DIR`, `PYTHON_BIN`, and `EXP_NAME` in `run_infer_HEROS.sh`.

```bash
bash run_infer_HEROS.sh
```

Alternatively, evaluate a trained model directly:

```bash
python inference.py \
    --best_model_path ./best_model/ele_HEROS_epoch15/best_ele_HEROS_epoch15_total_rsum.pth \
    --test_txt_path ./feature/Elephant/test/txt_features_CLIP.pt \
    --test_txt_mask_path ./feature/Elephant/test/txt_masks_CLIP.pt \
    --test_cld_path ./feature/Elephant/test/pc_features_DGCNN.pt \
    --test_link_path ./save/Elephant_link_test.json \
    --txt_block_size 20 \
    --cld_block_size 20 \
    --recall_idx "1,5,10" \
    --d_txt 512 \
    --d_pcd 512 \
    --d_model 512 \
    --nhead 64 \
    --num_layers 6 \
    --dropout 0.1 \
    --hyperbolic_c 1.0 \
    --loss_temp 0.07 \
    --loss_lambda 0.2 \
    --loss_global_local_lambda 0.5 \
    --loss_intra_lambda 0.5 \
    --loss_rel_lambda 0.5 \
    --loss_entail_alpha 0.1 \
    --loss_eta_inter 1.0 \
    --loss_eta_intra 1.2 \
    --loss_global_local_temp 0.07 \
    --num_factors 32 \
    --tau_anchor 0.5 \
    --sigma_radial 1.0 \
    --lambda_radial 1.0 \
    --lambda_reliability_intra 1.0 \
    --lambda_reliability_cross 0.5 \
    --outward_q 2.0 \
    --product_metric l1
```

The evaluation reports bidirectional retrieval performance using Recall@1, Recall@5, Recall@10, and RSum.
