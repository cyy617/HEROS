import argparse
import json
import os
from typing import Optional

import torch
import time

from model_metric_ablation import RetrievalModel
from recall import evaluation


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _default_mask_path(feature_path: str) -> str:
    return feature_path.replace("txt_features_", "txt_masks_")


def get_all_T3D(link, txt_pth, cld_pth, txt_mask_pth: Optional[str] = None):
    """
    Load text / point-cloud features and optional text masks for evaluation.

    link item format:
        [[text_feature_path, text_index], [pc_feature_path, pc_index]]

    Returns:
        txt_features: [N_txt, Lt, D]
        txt_masks:    [N_txt, Lt] or None
        cld_features: [N_pc, Lp, D]
        link:         [[txt_index, pc_index], ...]
    """
    txt_features = torch.load(txt_pth, map_location="cpu")
    cld_features = torch.load(cld_pth, map_location="cpu")

    txt_masks = None
    if txt_mask_pth is not None and os.path.exists(txt_mask_pth):
        txt_masks = torch.load(txt_mask_pth, map_location="cpu").bool()
        print(f"Loaded text masks from {txt_mask_pth}: {tuple(txt_masks.shape)}", flush=True)
    elif txt_mask_pth is not None:
        print(f"Warning: text mask file not found: {txt_mask_pth}. Evaluation uses all text tokens.", flush=True)

    link = [[txt[1], cld[1]] for txt, cld in link]
    return txt_features, txt_masks, cld_features, link


def load_best_model(model: torch.nn.Module, best_model_path: str, strict: bool = True):
    """
    Load a trained HHCA model.

    By default, strict=True is used for formal inference. This prevents silent
    evaluation with unmatched parameters, especially when num_factors/factor_dim
    differ from training.
    """
    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f"Model file not found: {best_model_path}")

    checkpoint = torch.load(best_model_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    if strict:
        model.load_state_dict(state_dict, strict=True)
        print(f"Model loaded strictly from {best_model_path}", flush=True)
        return model

    # Non-strict loading is only intended for quick debugging / warm-start checks.
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Model loaded non-strictly from {best_model_path}", flush=True)
    if missing:
        print(f"Missing keys ({len(missing)}): {missing[:20]}{' ...' if len(missing) > 20 else ''}", flush=True)
    if unexpected:
        print(f"Unexpected keys ({len(unexpected)}): {unexpected[:20]}{' ...' if len(unexpected) > 20 else ''}", flush=True)
    return model


def parse_command_line():
    parser = argparse.ArgumentParser(description="Evaluate HHCA retrieval model.")

    # Paths.
    parser.add_argument("--best_model_path", "-s", default=None, type=str,
                        help="Path to a saved model. If omitted, it is inferred from exp_name and best_model_metric.")
    parser.add_argument("--best_model_metric", default="r1", choices=["r1", "r5", "r10"],
                        help="Which best checkpoint to use when best_model_path is omitted.")
    parser.add_argument("--exp_name", type=str, default="default_exp")
    parser.add_argument("--test_txt_path", "-tetp", default="./feature/Elephant/test/txt_features_CLIP.pt", type=str)
    parser.add_argument("--test_txt_mask_path", default=None, type=str)
    parser.add_argument("--test_cld_path", "-tecp", default="./feature/Elephant/test/pc_features_DGCNN.pt", type=str)
    parser.add_argument("--test_link_path", "-tel", default="./save/Elephant_link_test.json", type=str)

    # Evaluation.
    parser.add_argument("--txt_block_size", default=50, type=int)
    parser.add_argument("--cld_block_size", default=50, type=int)
    parser.add_argument("--recall_idx", default="1,5,10", type=str,
                        help="Comma-separated recall values, e.g., 1,5,10.")
    parser.add_argument("--non_strict_load", action="store_true",
                        help="Use strict=False when loading. Mainly for debugging, not recommended for final inference.")

    # Basic model arguments. Must match training.
    parser.add_argument("--nhead", "-nh", default=64, type=int)
    parser.add_argument("--dropout", "-dp", default=0.1, type=float)
    parser.add_argument("--num_layers", "-layers", default=6, type=int)
    parser.add_argument("--d_txt", "-dtxt", default=512, type=int)
    parser.add_argument("--d_pcd", "-dpcd", default=512, type=int)
    parser.add_argument("--d_model", "-dm", default=512, type=int)

    # Kept for compatibility with old commands; currently unused by RetrievalModel.
    parser.add_argument("--rank", "-rk", default=256, type=int)

    # Lorentz / contrastive / ordering loss. These must also match training
    # because some temperatures are trainable Parameters inside the loss module.
    parser.add_argument("--hyperbolic_c", type=float, default=1.0)
    parser.add_argument("--loss_temp", type=float, default=0.07)
    parser.add_argument("--loss_lambda", type=float, default=0.2, help="Weight for global ordering loss.")
    parser.add_argument("--loss_global_local_lambda", type=float, default=1.0,
                        help="Weight for angular local-global contrastive loss.")
    parser.add_argument("--loss_intra_lambda", type=float, default=0.5,
                        help="Weight for intra-modal local-global ordering loss.")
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

    # HHCA-specific arguments. Must match training.
    parser.add_argument("--num_factors", type=int, default=32)
    parser.add_argument("--factor_dim", type=int, default=None)
    parser.add_argument("--tau_anchor", type=float, default=0.5,
                        help="Softmax temperature for OEM reliability weights.")
    parser.add_argument("--sigma_radial", type=float, default=1.0)
    parser.add_argument("--lambda_radial", type=float, default=1.0)
    parser.add_argument("--lambda_reliability_intra", type=float, default=1.0)
    parser.add_argument("--lambda_reliability_cross", type=float, default=1.0)
    parser.add_argument("--outward_q", type=float, default=1.0)
    parser.add_argument("--product_metric", type=str, default="l1", choices=["l1", "l2", "min", "max"])

    args = parser.parse_args()

    if args.best_model_path is None:
        args.best_model_path = os.path.join(
            "./best_model",
            args.exp_name,
            f"best_{args.exp_name}_{args.best_model_metric}.pth",
        )

    if args.test_txt_mask_path is None:
        args.test_txt_mask_path = _default_mask_path(args.test_txt_path)

    args.recall_idx = [int(x.strip()) for x in args.recall_idx.split(",") if x.strip()]
    return args


def build_model(args):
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

    print(
        "HHCA config: "
        f"num_factors={args.num_factors}, factor_dim={args.factor_dim}, "
        f"tau_anchor={args.tau_anchor}, outward_q={args.outward_q}, "
        f"lambda_radial={args.lambda_radial}, "
        f"lambda_intra={args.lambda_reliability_intra}, "
        f"lambda_cross={args.lambda_reliability_cross}",
        flush=True,
    )
    return model



def benchmark_inference_time(
    model,
    txt_features,
    cld_features,
    txt_masks=None,
    txt_block_size=20,
    cld_block_size=20,
    warmup=5,
    repeat=20,
):
    """
    Measure single-query retrieval latency over the complete gallery.

    T2C: one text query retrieves all point clouds.
    C2T: one point-cloud query retrieves all texts.

    Offline feature extraction and data loading are excluded.
    """

    model.eval()

    query_txt = txt_features[:1]
    query_cld = cld_features[:1]
    query_txt_mask = txt_masks[:1] if txt_masks is not None else None

    def synchronize():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.no_grad()
    def run_t2c():
        similarity_blocks = []

        for start in range(0, cld_features.size(0), cld_block_size):
            end = min(start + cld_block_size, cld_features.size(0))

            similarity = model(
                query_txt,
                cld_features[start:end],
                text_mask=query_txt_mask,
            )
            similarity_blocks.append(similarity)

        return torch.cat(similarity_blocks, dim=1)

    @torch.no_grad()
    def run_c2t():
        similarity_blocks = []

        for start in range(0, txt_features.size(0), txt_block_size):
            end = min(start + txt_block_size, txt_features.size(0))

            text_block = txt_features[start:end]
            mask_block = (
                txt_masks[start:end]
                if txt_masks is not None
                else None
            )

            similarity = model(
                text_block,
                query_cld,
                text_mask=mask_block,
            )
            similarity_blocks.append(similarity)

        return torch.cat(similarity_blocks, dim=0)

    def measure(run_function):
        # GPU warm-up
        for _ in range(warmup):
            _ = run_function()

        synchronize()
        start_time = time.perf_counter()

        for _ in range(repeat):
            _ = run_function()

        synchronize()
        elapsed_time = time.perf_counter() - start_time

        return elapsed_time * 1000.0 / repeat

    t2c_time_ms = measure(run_t2c)
    c2t_time_ms = measure(run_c2t)
    average_time_ms = (t2c_time_ms + c2t_time_ms) / 2.0

    print("\n" + "=" * 65, flush=True)
    print("Inference Time", flush=True)
    print("=" * 65, flush=True)
    print(
        f"T2C latency: {t2c_time_ms:.3f} ms/query "
        f"(gallery size: {cld_features.size(0)})",
        flush=True,
    )
    print(
        f"C2T latency: {c2t_time_ms:.3f} ms/query "
        f"(gallery size: {txt_features.size(0)})",
        flush=True,
    )
    print(
        f"Average latency: {average_time_ms:.3f} ms/query",
        flush=True,
    )
    print("=" * 65 + "\n", flush=True)

    return t2c_time_ms, c2t_time_ms, average_time_ms



def inference():
    args = parse_command_line()

    with open(args.test_link_path, "r", encoding="utf-8") as f:
        test_link = json.load(f)

    txt_test, txt_test_mask, cld_test, link_test = get_all_T3D(
        test_link,
        args.test_txt_path,
        args.test_cld_path,
        args.test_txt_mask_path,
    )
    print(
        f"test txt size: {tuple(txt_test.size())}\n"
        f"cld size: {tuple(cld_test.size())}\n"
        f"link size: {len(link_test)}",
        flush=True,
    )

    txt_test = txt_test.to(device)
    cld_test = cld_test.to(device)
    if txt_test_mask is not None:
        txt_test_mask = txt_test_mask.to(device)

    model = build_model(args)
    model = load_best_model(model, args.best_model_path, strict=not args.non_strict_load)
    model.eval()


    benchmark_inference_time(
        model=model,
        txt_features=txt_test,
        cld_features=cld_test,
        txt_masks=txt_test_mask,
        txt_block_size=args.txt_block_size,
        cld_block_size=args.cld_block_size,
        warmup=5,
        repeat=20,
    )


    with torch.no_grad():
        print("\n--- Starting Evaluation: Text-to-Cloud ---", flush=True)
        recalls_t2c, mr_t2c, mrr_t2c = evaluation(
            txt_test,
            cld_test,
            link_test,
            sim_func=model,
            t2c=True,
            txt_block_size=args.txt_block_size,
            cld_block_size=args.cld_block_size,
            recall_idx=args.recall_idx,
            txt_mask_feature=txt_test_mask,
        )
        recall_str = ", ".join([f"R@{k}: {v:.4f}" for k, v in zip(args.recall_idx, recalls_t2c)])
        print(f"T2P Results -> {recall_str}", flush=True)
        print(f"              MR: {mr_t2c:.2f}, MRR: {mrr_t2c:.4f}", flush=True)

        print("\n--- Starting Evaluation: Cloud-to-Text ---", flush=True)
        recalls_c2t, mr_c2t, mrr_c2t = evaluation(
            txt_test,
            cld_test,
            link_test,
            sim_func=model,
            t2c=False,
            txt_block_size=args.txt_block_size,
            cld_block_size=args.cld_block_size,
            recall_idx=args.recall_idx,
            txt_mask_feature=txt_test_mask,
        )
        recall_str = ", ".join([f"R@{k}: {v:.4f}" for k, v in zip(args.recall_idx, recalls_c2t)])
        print(f"P2T Results -> {recall_str}", flush=True)
        print(f"              MR: {mr_c2t:.2f}, MRR: {mrr_c2t:.4f}", flush=True)

    print("\n--- All evaluations completed ---", flush=True)


if __name__ == "__main__":
    inference()
