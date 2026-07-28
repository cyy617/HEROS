import argparse
import gc
import json
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset
from transformers import get_linear_schedule_with_warmup
import tqdm

#from model import RetrievalModel
from model_metric_ablation import RetrievalModel
from recall import evaluation


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def print_parameter_statistics(model: torch.nn.Module) -> None:
    """Print total/trainable parameter counts and parameter storage."""

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    frozen_params = total_params - trainable_params

    # Actual storage determined by parameter dtype.
    total_bytes = sum(
        p.numel() * p.element_size() for p in model.parameters()
    )
    trainable_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n" + "=" * 70, flush=True)
    print("Model Parameter Statistics", flush=True)
    print("=" * 70, flush=True)

    print(
        f"Total parameters:     {total_params:,} "
        f"({total_params / 1e6:.3f} M)",
        flush=True,
    )
    print(
        f"Trainable parameters: {trainable_params:,} "
        f"({trainable_params / 1e6:.3f} M)",
        flush=True,
    )
    print(
        f"Frozen parameters:    {frozen_params:,} "
        f"({frozen_params / 1e6:.3f} M)",
        flush=True,
    )
    print(
        f"Total parameter size:     "
        f"{total_bytes / (1024 ** 2):.2f} MiB",
        flush=True,
    )
    print(
        f"Trainable parameter size: "
        f"{trainable_bytes / (1024 ** 2):.2f} MiB",
        flush=True,
    )

    print("-" * 70, flush=True)
    print("Trainable parameters by component:", flush=True)

    # Parameters directly registered under RetrievalModel,
    # such as log_c, log_alpha_txt, and log_alpha_pcd.
    direct_params = sum(
        p.numel()
        for p in model.parameters(recurse=False)
        if p.requires_grad
    )
    if direct_params > 0:
        print(
            f"{'[direct parameters]':30s}: "
            f"{direct_params:>12,} "
            f"({direct_params / 1e6:.6f} M)",
            flush=True,
        )

    for name, module in model.named_children():
        module_params = sum(
            p.numel() for p in module.parameters() if p.requires_grad
        )
        print(
            f"{name:30s}: "
            f"{module_params:>12,} "
            f"({module_params / 1e6:.6f} M)",
            flush=True,
        )

    print("=" * 70 + "\n", flush=True)


class LinkedFeatureDataset(Dataset):
    """
    Dataset for linked text / point-cloud features.

    Each item in links has the form:
        [[text_feature_path, text_index], [pc_feature_path, pc_index]]

    Text masks are optional. If the mask file is absent, collate_fn will create
    an all-valid mask, so the training script can still run on older features.
    """

    def __init__(self, links, text_mask_path: Optional[str] = None):
        self.links = links
        self.text_cache = {}
        self.pc_cache = {}
        self.text_mask_cache = None

        if text_mask_path is not None and os.path.exists(text_mask_path):
            self.text_mask_cache = torch.load(text_mask_path, map_location="cpu")
            print(f"Loaded text masks from {text_mask_path}: {tuple(self.text_mask_cache.shape)}", flush=True)
        elif text_mask_path is not None:
            print(f"Warning: text mask file not found: {text_mask_path}. Use all-valid masks.", flush=True)

    def __len__(self):
        return len(self.links)

    def __getitem__(self, idx):
        text_info, pc_info = self.links[idx]
        text_path, text_idx = text_info
        pc_path, pc_idx = pc_info

        if text_path not in self.text_cache:
            self.text_cache[text_path] = torch.load(text_path, map_location="cpu")
        text_feat = self.text_cache[text_path][text_idx]

        if pc_path not in self.pc_cache:
            self.pc_cache[pc_path] = torch.load(pc_path, map_location="cpu")
        pc_feat = self.pc_cache[pc_path][pc_idx]

        text_mask = None
        if self.text_mask_cache is not None:
            text_mask = self.text_mask_cache[text_idx]

        return text_feat, text_mask, pc_feat, torch.tensor(pc_idx, dtype=torch.long)


def collate_fn(batch):
    text_list, text_mask_list, pc_list, pc_indices = [], [], [], []

    for text, text_mask, pc, pc_idx in batch:
        text_list.append(text)
        text_mask_list.append(text_mask)
        pc_list.append(pc)
        pc_indices.append(pc_idx)

    text_feats = torch.stack(text_list, dim=0)       # [B, Lt, D]
    pc_feats = torch.stack(pc_list, dim=0)           # [B, Lp, D]
    pc_indices = torch.stack(pc_indices, dim=0).long()

    if text_mask_list[0] is None:
        text_masks = torch.ones(text_feats.shape[:2], dtype=torch.bool)
    else:
        text_masks = torch.stack(text_mask_list, dim=0).bool()

    return text_feats, text_masks, pc_feats, pc_indices


def get_all_T3D(link, txt_pth, cld_pth, txt_mask_pth: Optional[str] = None):
    txt_features = torch.load(txt_pth, map_location="cpu")
    cld_features = torch.load(cld_pth, map_location="cpu")

    txt_masks = None
    if txt_mask_pth is not None and os.path.exists(txt_mask_pth):
        txt_masks = torch.load(txt_mask_pth, map_location="cpu").bool()
        print(f"Loaded eval text masks from {txt_mask_pth}: {tuple(txt_masks.shape)}", flush=True)
    elif txt_mask_pth is not None:
        print(f"Warning: eval text mask file not found: {txt_mask_pth}. Eval uses all tokens.", flush=True)

    link = [[txt[1], cld[1]] for txt, cld in link]
    return txt_features, txt_masks, cld_features, link


def load_checkpoint(model, optimizer, scheduler, checkpoint_path, resume: bool = False):
    """
    Load checkpoint for bidirectional evaluation.

    The returned best metrics follow the first code:
        T2C: R@1/R@5/R@10
        C2T: R@1/R@5/R@10
        Total RSum: T2C RSum + C2T RSum

    It also keeps backward compatibility with older checkpoints that only stored
    best_recall_at_1/5/10.
    """
    default_values = (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    if not resume:
        print("Resume is disabled. Starting from scratch.", flush=True)
        return default_values

    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}. Starting from scratch.", flush=True)
        return default_values

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    start_epoch = int(checkpoint.get("epoch", 0))

    # New bidirectional keys.
    best_t2c_r1 = float(checkpoint.get("best_t2c_r1", checkpoint.get("best_recall_at_1", 0.0)))
    best_t2c_r5 = float(checkpoint.get("best_t2c_r5", checkpoint.get("best_recall_at_5", 0.0)))
    best_t2c_r10 = float(checkpoint.get("best_t2c_r10", checkpoint.get("best_recall_at_10", 0.0)))
    best_c2t_r1 = float(checkpoint.get("best_c2t_r1", 0.0))
    best_c2t_r5 = float(checkpoint.get("best_c2t_r5", 0.0))
    best_c2t_r10 = float(checkpoint.get("best_c2t_r10", 0.0))
    best_total_rsum = float(checkpoint.get("best_total_rsum", 0.0))

    print(
        f"Loaded checkpoint from {checkpoint_path}, start_epoch={start_epoch}\n"
        f"Best T2C: R@1={best_t2c_r1:.4f}, R@5={best_t2c_r5:.4f}, R@10={best_t2c_r10:.4f}\n"
        f"Best C2T: R@1={best_c2t_r1:.4f}, R@5={best_c2t_r5:.4f}, R@10={best_c2t_r10:.4f}\n"
        f"Best total RSum={best_total_rsum:.4f}",
        flush=True,
    )

    return (
        start_epoch,
        best_t2c_r1,
        best_t2c_r5,
        best_t2c_r10,
        best_c2t_r1,
        best_c2t_r5,
        best_c2t_r10,
        best_total_rsum,
    )


def _loss_value(loss_dict, new_key: str, old_key: Optional[str] = None):
    if new_key in loss_dict:
        return loss_dict[new_key].item()
    if old_key is not None and old_key in loss_dict:
        return loss_dict[old_key].item()
    return 0.0


def train_save_checkpoint(
    model,
    dataloader,
    optimizer,
    scheduler,
    txt,
    txt_mask,
    cld,
    link,
    save_model_path,
    checkpoint_path,
    num_epochs=100,
    args=None,
):
    (
        start_epoch,
        best_t2c_r1,
        best_t2c_r5,
        best_t2c_r10,
        best_c2t_r1,
        best_c2t_r5,
        best_c2t_r10,
        best_total_rsum,
    ) = load_checkpoint(model, optimizer, scheduler, checkpoint_path, resume=args.resume)

    txt = txt.to(device)
    cld = cld.to(device)
    if txt_mask is not None:
        txt_mask = txt_mask.to(device)

    for epoch in tqdm.trange(start_epoch, num_epochs):
        print("Epoch——————", epoch + 1, flush=True)
        model.train()
        epoch_losses = []

        for batch_idx, (text, text_mask, point_clouds, pc_indices) in enumerate(dataloader):
            text = text.to(device)
            text_mask = text_mask.to(device)
            point_clouds = point_clouds.to(device)
            pc_indices = pc_indices.to(device)

            optimizer.zero_grad(set_to_none=True)

            loss, loss_dict = model(
                text,
                point_clouds,
                text_mask=text_mask,
                pc_indices=pc_indices,
                return_details=True,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()

            epoch_losses.append(loss.item())

            if (batch_idx + 1) % args.log_interval == 0:
                print(
                    f"[Epoch {epoch + 1}/{num_epochs}] "
                    f"[Batch {batch_idx + 1}/{len(dataloader)}] "
                    f"total={_loss_value(loss_dict, 'total_loss'):.4f} | "
                    f"global_cont={_loss_value(loss_dict, 'loss_global_cont'):.4f} | "
                    f"local_cont={_loss_value(loss_dict, 'loss_global_local'):.4f} | "
                    f"global_ord={_loss_value(loss_dict, 'loss_global_ord', 'loss_global_ent'):.4f} | "
                    f"local_ord={_loss_value(loss_dict, 'loss_intra'):.4f} | "
                    f"rel={_loss_value(loss_dict, 'loss_rel', 'loss_uncert'):.4f} || "
                    f"w_local_cont={_loss_value(loss_dict, 'weighted_global_local'):.4f} | "
                    f"w_global_ord={_loss_value(loss_dict, 'weighted_global_ord', 'weighted_global_ent'):.4f} | "
                    f"w_local_ord={_loss_value(loss_dict, 'weighted_intra'):.4f} | "
                    f"w_rel={_loss_value(loss_dict, 'weighted_rel', 'weighted_uncert'):.4f}",
                    flush=True,
                )

            del text, text_mask, point_clouds, pc_indices, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

        # ==================== Bidirectional evaluation ====================
        # This is the main feature copied from the first code and integrated
        # with the second code's text-mask-aware evaluation.
        model.eval()
        with torch.no_grad():
            recalls_t2c, mr_t2c, mrr_t2c = evaluation(
                txt,
                cld,
                link,
                sim_func=model,
                t2c=True,
                recall_idx=[1, 5, 10],
                txt_mask_feature=txt_mask,
            )
            recalls_c2t, mr_c2t, mrr_c2t = evaluation(
                txt,
                cld,
                link,
                sim_func=model,
                t2c=False,
                recall_idx=[1, 5, 10],
                txt_mask_feature=txt_mask,
            )

        t2c_r1, t2c_r5, t2c_r10 = recalls_t2c
        c2t_r1, c2t_r5, c2t_r10 = recalls_c2t

        rsum_t2c = t2c_r1 + t2c_r5 + t2c_r10
        rsum_c2t = c2t_r1 + c2t_r5 + c2t_r10
        total_rsum = rsum_t2c + rsum_c2t

        print(f"Epoch: {epoch + 1}/{num_epochs}, Loss: {epoch_loss:.4f}", flush=True)
        print(
            f"[T2C Text→Cloud] R@1: {t2c_r1:.4f} | R@5: {t2c_r5:.4f} | R@10: {t2c_r10:.4f} | "
            f"RSum: {rsum_t2c:.4f} | MR: {mr_t2c:.2f} | MRR: {mrr_t2c:.4f}",
            flush=True,
        )
        print(
            f"[C2T Cloud→Text] R@1: {c2t_r1:.4f} | R@5: {c2t_r5:.4f} | R@10: {c2t_r10:.4f} | "
            f"RSum: {rsum_c2t:.4f} | MR: {mr_c2t:.2f} | MRR: {mrr_c2t:.4f}",
            flush=True,
        )
        print(f"[Bidirectional total RSum]: {total_rsum:.4f}", flush=True)

        base_path, ext = os.path.splitext(save_model_path)
        os.makedirs(os.path.dirname(save_model_path), exist_ok=True)

        # ==================== Save best models ====================
        # T2C best models.
        if t2c_r1 > best_t2c_r1:
            best_t2c_r1 = t2c_r1
            torch.save(model.state_dict(), f"{base_path}_t2c_r1{ext}")
            print(f"Saved best T2C R@1 model: {best_t2c_r1:.4f}", flush=True)

        if t2c_r5 > best_t2c_r5:
            best_t2c_r5 = t2c_r5
            torch.save(model.state_dict(), f"{base_path}_t2c_r5{ext}")
            print(f"Saved best T2C R@5 model: {best_t2c_r5:.4f}", flush=True)

        if t2c_r10 > best_t2c_r10:
            best_t2c_r10 = t2c_r10
            torch.save(model.state_dict(), f"{base_path}_t2c_r10{ext}")
            print(f"Saved best T2C R@10 model: {best_t2c_r10:.4f}", flush=True)

        # C2T best models.
        if c2t_r1 > best_c2t_r1:
            best_c2t_r1 = c2t_r1
            torch.save(model.state_dict(), f"{base_path}_c2t_r1{ext}")
            print(f"Saved best C2T R@1 model: {best_c2t_r1:.4f}", flush=True)

        if c2t_r5 > best_c2t_r5:
            best_c2t_r5 = c2t_r5
            torch.save(model.state_dict(), f"{base_path}_c2t_r5{ext}")
            print(f"Saved best C2T R@5 model: {best_c2t_r5:.4f}", flush=True)

        if c2t_r10 > best_c2t_r10:
            best_c2t_r10 = c2t_r10
            torch.save(model.state_dict(), f"{base_path}_c2t_r10{ext}")
            print(f"Saved best C2T R@10 model: {best_c2t_r10:.4f}", flush=True)

        # Recommended model selection: best bidirectional total RSum.
        if total_rsum > best_total_rsum:
            best_total_rsum = total_rsum
            torch.save(model.state_dict(), f"{base_path}_total_rsum{ext}")
            print(f"Saved best total RSum model: {best_total_rsum:.4f}", flush=True)

        if (epoch + 1) % args.checkpoint_interval == 0:
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_t2c_r1": best_t2c_r1,
                "best_t2c_r5": best_t2c_r5,
                "best_t2c_r10": best_t2c_r10,
                "best_c2t_r1": best_c2t_r1,
                "best_c2t_r5": best_c2t_r5,
                "best_c2t_r10": best_c2t_r10,
                "best_total_rsum": best_total_rsum,
                "args": vars(args),
            }
            torch.save(checkpoint, checkpoint_path)
            print(f"Checkpoint saved at epoch {epoch + 1}: {checkpoint_path}", flush=True)
            del checkpoint

        del recalls_t2c, recalls_c2t, mr_t2c, mr_c2t, mrr_t2c, mrr_c2t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    print("\n" + "=" * 60, flush=True)
    print("Training finished - best bidirectional retrieval metrics", flush=True)
    print("=" * 60, flush=True)
    print(f"[T2C Text→Cloud]  R@1: {best_t2c_r1:.4f} | R@5: {best_t2c_r5:.4f} | R@10: {best_t2c_r10:.4f}", flush=True)
    print(f"[C2T Cloud→Text]  R@1: {best_c2t_r1:.4f} | R@5: {best_c2t_r5:.4f} | R@10: {best_c2t_r10:.4f}", flush=True)
    print(f"[Bidirectional total RSum]: {best_total_rsum:.4f}", flush=True)
    print("=" * 60, flush=True)

def parse_command_line():
    parser = argparse.ArgumentParser(description="Train HHCA retrieval model.")

    # Paths.
    parser.add_argument("--save_model_path", "-s", default="./best_model/bestEle.pth", type=str)
    parser.add_argument("--checkpoint_path", "-c", default="./checkpoint/Ele.pth", type=str)
    parser.add_argument("--train_txt_path", "-trtp", default="./feature/Elephant/train/txt_features_CLIP.pt", type=str)
    parser.add_argument("--train_cld_path", "-trcp", default="./feature/Elephant/train/pc_features_DGCNN.pt", type=str)
    parser.add_argument("--train_link_path", "-trl", default="./save/Elephant_link_train.json", type=str)
    parser.add_argument("--train_txt_mask_path", default=None, type=str)
    parser.add_argument("--test_txt_path", "-tetp", default="./feature/Elephant/test/txt_features_CLIP.pt", type=str)
    parser.add_argument("--test_cld_path", "-tecp", default="./feature/Elephant/test/pc_features_DGCNN.pt", type=str)
    parser.add_argument("--test_link_path", "-tel", default="./save/Elephant_link_test.json", type=str)
    parser.add_argument("--test_txt_mask_path", default=None, type=str)
    parser.add_argument("--exp_name", type=str, default="default_exp")

    # Basic model / optimization.
    parser.add_argument("--batch_size", "-b", default=256, type=int)
    parser.add_argument("--nhead", "-nh", default=64, type=int)
    parser.add_argument("--dropout", "-dp", default=0.1, type=float)
    parser.add_argument("--num_layers", "-layers", default=6, type=int)
    parser.add_argument("--d_txt", "-dtxt", default=512, type=int)
    parser.add_argument("--d_pcd", "-dpcd", default=512, type=int)
    parser.add_argument("--d_model", "-dm", default=512, type=int)
    parser.add_argument("--num_epochs", "-epo", default=100, type=int)
    parser.add_argument("--learning_rate", "-lr", default=0.002, type=float)
    parser.add_argument("--warmup_ratio", default=0.1, type=float)
    parser.add_argument("--warmup_steps", default=-1, type=int, help="Fixed number of warmup steps. If >= 0, it overrides warmup_ratio.")
    parser.add_argument( "--total_steps", default=-1,   type=int,  help="Fixed total scheduler steps. If > 0, override len(train_loader) * num_epochs.")
    parser.add_argument("--grad_clip", default=1.0, type=float)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint_interval", default=25, type=int)
    parser.add_argument("--log_interval", default=50, type=int)

    # Kept for compatibility with old scripts; currently unused by RetrievalModel.
    parser.add_argument("--rank", "-rk", default=256, type=int)

    # Lorentz / contrastive / ordering loss.
    parser.add_argument("--hyperbolic_c", type=float, default=1.0)
    parser.add_argument("--loss_temp", type=float, default=0.07)
    parser.add_argument("--loss_lambda", type=float, default=0.2, help="Weight for global ordering loss.")
    parser.add_argument("--loss_global_local_lambda", type=float, default=1.0, help="Weight for angular local-global contrastive loss.")
    parser.add_argument("--loss_intra_lambda", type=float, default=0.5, help="Weight for intra-modal local-global ordering loss.")
    parser.add_argument(
        "--loss_uncertainty_lambda",
        "--loss_rel_lambda",
        dest="loss_uncertainty_lambda",
        type=float,
        default=10.0,
        help="Weight for reliability regularization. The old name is kept for compatibility.",
    )
    parser.add_argument("--loss_entail_alpha", type=float, default=0.1)
    parser.add_argument("--loss_eta_inter", type=float, default=1.0)
    parser.add_argument("--loss_eta_intra", type=float, default=1.2)
    parser.add_argument("--loss_global_local_temp", type=float, default=0.07)

    # HHCA-specific arguments.
    parser.add_argument("--num_factors", type=int, default=32)
    parser.add_argument("--factor_dim", type=int, default=None)
    parser.add_argument("--tau_anchor", type=float, default=1.0, help="Softmax temperature for OEM reliability weights.")
    parser.add_argument("--sigma_radial", type=float, default=1.0)
    parser.add_argument("--lambda_radial", type=float, default=1.0)
    parser.add_argument("--lambda_reliability_intra", type=float, default=1.0)
    parser.add_argument("--lambda_reliability_cross", type=float, default=1.0)
    parser.add_argument("--outward_q", type=float, default=2.0)
    parser.add_argument("--product_metric", type=str, default="l1", choices=["l1", "l2", "min", "max"], help="Fusion metric across Lorentz semantic trees.")
    return parser.parse_args()


def _default_mask_path(feature_path: str) -> str:
    return feature_path.replace("txt_features_", "txt_masks_")


def t_Lmodel():
    args = parse_command_line()

    if args.train_txt_mask_path is None:
        args.train_txt_mask_path = _default_mask_path(args.train_txt_path)
    if args.test_txt_mask_path is None:
        args.test_txt_mask_path = _default_mask_path(args.test_txt_path)

    with open(args.train_link_path, "r", encoding="utf-8") as f:
        train_link = json.load(f)

    txt_train_size = train_link[-1][0][1]
    cld_train_size = train_link[-1][1][1]
    print(f"train txt size: {txt_train_size + 1}\ncld size: {cld_train_size + 1}\nlink size: {len(train_link)}", flush=True)

    train_dataset = LinkedFeatureDataset(train_link, text_mask_path=args.train_txt_mask_path)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    with open(args.test_link_path, "r", encoding="utf-8") as f:
        test_link = json.load(f)

    txt_test, txt_test_mask, cld_test, link_test = get_all_T3D(
        test_link,
        args.test_txt_path,
        args.test_cld_path,
        args.test_txt_mask_path,
    )
    print(f"test txt size: {txt_test.size()}\ncld size: {cld_test.size()}\nlink size: {len(link_test)}", flush=True)

    model = RetrievalModel(
        d_model=args.d_model,
        d_txt=args.d_txt,
        d_pcd=args.d_pcd,
        n_head=args.nhead,
        dropout=args.dropout,
        num_layers=args.num_layers,
        hyperbolic_c=args.hyperbolic_c,
        loss_temp=args.loss_temp,
        loss_lambda=args.loss_lambda,
        loss_global_local_lambda=args.loss_global_local_lambda,
        loss_intra_lambda=args.loss_intra_lambda,
        loss_uncertainty_lambda=args.loss_uncertainty_lambda,
        loss_entail_alpha=args.loss_entail_alpha,
        loss_eta_inter=args.loss_eta_inter,
        loss_eta_intra=args.loss_eta_intra,
        loss_global_local_temp=args.loss_global_local_temp,
        num_factors=args.num_factors,
        factor_dim=args.factor_dim,
        tau_anchor=args.tau_anchor,
        sigma_radial=args.sigma_radial,
        lambda_radial=args.lambda_radial,
        lambda_reliability_intra=args.lambda_reliability_intra,
        lambda_reliability_cross=args.lambda_reliability_cross,
        outward_q=args.outward_q,
        product_metric=args.product_metric,
    ).to(device)


    print_parameter_statistics(model)


    print(
        "HHCA config: "
        f"num_factors={args.num_factors}, factor_dim={args.factor_dim}, "
        f"tau_anchor={args.tau_anchor}, outward_q={args.outward_q}, "
        f"lambda_radial={args.lambda_radial}, "
        f"lambda_intra={args.lambda_reliability_intra}, "
        f"lambda_cross={args.lambda_reliability_cross}",
        flush=True,
    )

    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.91, 0.9993), eps=1e-8)

    if args.total_steps > 0:
        num_total_steps = args.total_steps
    else:
        num_total_steps = len(train_loader) * args.num_epochs

    if args.warmup_steps is not None and args.warmup_steps >= 0:
        num_warmup_steps = args.warmup_steps
    else:
        num_warmup_steps = int(num_total_steps * args.warmup_ratio)
    num_warmup_steps = min(num_warmup_steps, max(num_total_steps - 1, 0))
    print(
        f"Total training steps: {num_total_steps}, "
        f"Warmup steps: {num_warmup_steps}, "
        f"Warmup ratio: {args.warmup_ratio}",
        flush=True,
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_total_steps,
    )

    exp_save_dir = os.path.join("./best_model", args.exp_name)
    os.makedirs(exp_save_dir, exist_ok=True)
    args.save_model_path = os.path.join(exp_save_dir, f"best_{args.exp_name}.pth")

    # If the user keeps the default checkpoint path, avoid collisions across experiments.
    if args.checkpoint_path == "./checkpoint/Ele.pth":
        args.checkpoint_path = os.path.join("./checkpoint", args.exp_name, f"ckpt_{args.exp_name}.pth")

    train_save_checkpoint(
        model,
        train_loader,
        optimizer,
        scheduler,
        txt_test,
        txt_test_mask,
        cld_test,
        link_test,
        args.save_model_path,
        args.checkpoint_path,
        args.num_epochs,
        args=args,
    )


if __name__ == "__main__":
    t_Lmodel()
