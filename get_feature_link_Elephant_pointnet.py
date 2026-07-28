import sys
from pathlib import Path
# 自动添加项目根目录到Python路径
sys.path.append("/home/ubuntu/WorkSpace_cyy/H2ARN_UNCHA")
sys.path.append(str(Path(__file__).parent))

import argparse
import json
import os
import torch
import numpy as np
import gc

from backbone.pc_encoder.PointNet.PointNet import PointNetEncoder
from backbone.pc_encoder.PointNet2.PointNet2 import PointNet2Encoder
from backbone.pc_encoder.DGCNN.DGCNN import DGCNN
from backbone.txt_encoder.CLIP_encoder import encode_text_single, get_text_mask_single
from backbone.txt_encoder.Bert_encoder import encode_text_single_with_bert, get_text_mask_single_with_bert
from utils.fps import fps_1
from transformers import CLIPProcessor, CLIPModel, BertModel, BertTokenizer


def clear_gpu_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def augment_pointcloud_to_9d(pointcloud_6d):
    xyz = pointcloud_6d[:, :3]

    xyz_min = np.min(xyz, axis=0)
    xyz_max = np.max(xyz, axis=0)
    xyz_range = xyz_max - xyz_min
    xyz_range[xyz_range == 0] = 1e-8

    normalized_xyz = (xyz - xyz_min) / xyz_range

    pointcloud_9d = np.hstack((pointcloud_6d[:, :6], normalized_xyz))
    
    return pointcloud_9d


def load_encoder_state(path, device, pc_model):
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    if pc_model == 'pointnet':
        state_dict = {
            k.replace('feat.', '', 1): v
            for k, v in state_dict.items()
            if k.startswith('feat.')
        }

    return state_dict


def load_point_cloud(args, obj_name):
    candidate_paths = [
        os.path.join(args.pcd_dir, obj_name, "model.txt"),
        os.path.join(args.pcd_dir, obj_name, "model.ply"),
        os.path.join(args.base_data_dir, "pcd_normalize", obj_name, "model.txt"),
        os.path.join(args.base_data_dir, "pcd_normalize", obj_name, "model.ply"),
    ]

    pc_path = next((path for path in candidate_paths if os.path.exists(path)), None)
    if pc_path is None:
        print(f"Warning: Point cloud file not found for {obj_name}. Checked: {candidate_paths}", flush=True)
        return None

    if pc_path.endswith(".txt"):
        points = np.loadtxt(pc_path, delimiter=' ')
    elif pc_path.endswith(".ply"):
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(pc_path)
        xyz = np.asarray(pcd.points, dtype=np.float32)
        rgb = np.asarray(pcd.colors, dtype=np.float32)
        if rgb.size > 0 and rgb.shape[0] == xyz.shape[0]:
            points = np.hstack((xyz, rgb))
        else:
            points = xyz
    else:
        raise ValueError(f"Unsupported point-cloud file: {pc_path}")

    if points.ndim == 1:
        points = points.reshape(1, -1)

    print(f"Loaded point cloud from {pc_path} with shape {points.shape}", flush=True)
    return points


def get_t3d_link(args):
    print(f"\n{'='*25}\nProcessing split: {args.split.upper()}\n{'='*25}")

    try:
        with open(args.caption_json, 'r', encoding='utf-8') as f:
            captions = json.load(f)
        print(f"Successfully loaded caption json: {args.caption_json}", flush=True)
    except Exception as e:
        print(f"Error loading caption JSON {args.caption_json}: {e}", flush=True)
        return

    print(f"PC Model: {args.pc_model}, Txt Model: {args.txt_model}")

    pc_model_instance = None
    try:
        if args.pc_model == 'pointnet':
            pc_model_instance = PointNetEncoder(args).to(args.device)
            state_dict = load_encoder_state(args.save_PointNet, args.device, args.pc_model)
            pc_model_instance.load_state_dict(state_dict, strict=False)
            print("Successfully loaded PC encoder model PointNet!", flush=True)
        elif args.pc_model == 'pointnet++':
            pc_model_instance = PointNet2Encoder(args).to(args.device)
            state_dict = load_encoder_state(args.save_PointNet2, args.device, args.pc_model)
            pc_model_instance.load_state_dict(state_dict, strict=False)
            print("Successfully loaded PC encoder model PointNet++!", flush=True)
        elif args.pc_model == 'DGCNN':
            pc_model_instance = DGCNN(args).to(args.device)
            checkpoint = torch.load(args.save_DGCNN, map_location=args.device)
            state_dict = checkpoint.get('state_dict', checkpoint)
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            pc_model_instance.load_state_dict(state_dict, strict=False)
            print(f"Successfully loaded single DGCNN model from {args.save_DGCNN}!", flush=True)
        else:
            raise Exception(f"PC model '{args.pc_model}' not implemented or invalid.")
        
        pc_model_instance.eval()
    except Exception as e:
        print(f"Error loading PC encoder model: {e}", flush=True)
        return
    
    text_model = None
    text_processor = None
    text_tokenizer = None
    try:
        if args.txt_model == 'CLIP':
            print("Loading CLIP model and processor once...", flush=True)
            local_dir = args.save_CLIP
            text_model = CLIPModel.from_pretrained(local_dir).to(args.device)
            text_processor = CLIPProcessor.from_pretrained(local_dir)
            text_model.eval()
            print("CLIP model loaded successfully.", flush=True)
        elif args.txt_model == 'BERT':
            local_dir = args.save_BERT
            text_model = BertModel.from_pretrained(local_dir).to(args.device)
            text_tokenizer = BertTokenizer.from_pretrained(local_dir)
            text_model.eval()
            print("BERT model loaded successfully.", flush=True)
    except Exception as e:
        print(f"Error loading Text encoder model: {e}", flush=True)
        return

    all_pc_features_list = []
    all_txt_features_list = []
    all_txt_masks_list = []
    link_data = []
    pc_name_to_idx = {}
    
    for obj_name, obj_captions in captions["result"].items():
        print(f"--- Processing obj: {obj_name} ---", flush=True)
        
        current_pc_idx_in_list = pc_name_to_idx.get(obj_name, -1)

        if current_pc_idx_in_list == -1:
            try:
                points = load_point_cloud(args, obj_name)
                if points is None:
                    continue

                min_dims = 3 if args.pc_model in ['pointnet', 'pointnet++'] else 6
                if points.shape[1] < min_dims:
                    print(f"Error: Point cloud for {obj_name} has fewer than {min_dims} columns. Skipping.")
                    continue
                if points.shape[0] > args.num_points:
                    print(f"Downsampling from {points.shape[0]} to {args.num_points} points using FPS...")
                    
                    xyz_tensor = torch.from_numpy(points[:, :3]).to(args.device, dtype=torch.float)
                    _, sampled_indices_tensor = fps_1(xyz_tensor, args.num_points)
                    sampled_indices = sampled_indices_tensor.cpu().numpy()
     
                    points_sampled = points[sampled_indices, :]

                else:
                    points_sampled = points

                if args.pc_model in ['pointnet', 'pointnet++']:
                    pc_data = points_sampled[:, :3]
                else:
                    pc_data = augment_pointcloud_to_9d(points_sampled)
                pc_tensor_on_device = torch.tensor(pc_data, dtype=torch.float32).unsqueeze(0).transpose(1, 2).contiguous().to(args.device)
                
                with torch.no_grad():
                    pc_feature_tensor_on_device = pc_model_instance(pc_tensor_on_device).detach()
                    if args.pc_model in ['pointnet++', 'DGCNN']:
                        pc_feature_tensor_on_device = pc_feature_tensor_on_device.transpose(1, 2)
                    print(f"PC feature shape for {obj_name}: {pc_feature_tensor_on_device.shape}", flush=True)

                all_pc_features_list.append(pc_feature_tensor_on_device.cpu().squeeze(0))
                current_pc_idx_in_list = len(all_pc_features_list) - 1
                pc_name_to_idx[obj_name] = current_pc_idx_in_list
                
                del pc_tensor_on_device, pc_feature_tensor_on_device, points, points_sampled, pc_data
                clear_gpu_cache()

            except Exception as e:
                print(f"Error processing point cloud {obj_name}: {e}. Skipping.", flush=True)
                continue
        else:
            print(f"PC feature for {obj_name} already processed.", flush=True)
        
        if current_pc_idx_in_list != -1:
            for i, txt_caption in enumerate(obj_captions):
                current_txt_idx_in_list = len(all_txt_features_list)
                
                print(f"Processing caption {i+1} for {obj_name} (Global Txt Index: {current_txt_idx_in_list})", flush=True)
                
                try:
                    txt_feature_tensor_on_device = None
                    txt_mask_tensor = None

                    if args.txt_model == 'CLIP':
                        txt_feature_tensor_on_device = encode_text_single(
                            txt_caption,
                            text_model,
                            text_processor,
                            args.device
                        ).detach()

                        txt_mask_tensor = get_text_mask_single(
                            txt_caption,
                            text_processor,
                            args.device
                        )

                    elif args.txt_model == 'BERT':
                        txt_feature_tensor_on_device = encode_text_single_with_bert(
                            txt_caption,
                            text_model,
                            text_tokenizer,
                            args.device
                        ).detach()

                        txt_mask_tensor = get_text_mask_single_with_bert(
                            txt_caption,
                            text_tokenizer,
                            args.device
                        )

                    else:
                        raise Exception(f"Text model '{args.txt_model}' not implemented or invalid.")

                    print(f"Txt feature shape: {txt_feature_tensor_on_device.shape}", flush=True)

                    all_txt_features_list.append(txt_feature_tensor_on_device.cpu().squeeze(0))
                    all_txt_masks_list.append(txt_mask_tensor)

                    link_data.append([
                        [args.txt_feature_path, current_txt_idx_in_list],
                        [args.pc_feature_path, current_pc_idx_in_list]
                    ])
                    
                    del txt_feature_tensor_on_device
                    clear_gpu_cache()

                except Exception as e:
                    print(f"Error processing caption {i+1} for {obj_name}: {e}. Skipping this caption.", flush=True)

    print("\n--- Saving all accumulated features... ---", flush=True)
    
    os.makedirs(os.path.dirname(args.txt_feature_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.pc_feature_path), exist_ok=True)

    if all_pc_features_list:
        final_pc_features_tensor = torch.stack(all_pc_features_list)
        torch.save(final_pc_features_tensor, args.pc_feature_path)
        print(f"All PC features for {args.split} saved to {args.pc_feature_path} with shape {final_pc_features_tensor.shape}", flush=True)
    else:
        print("No PC features to save.", flush=True)

    if all_txt_features_list:
        final_txt_features_tensor = torch.stack(all_txt_features_list)
        torch.save(final_txt_features_tensor, args.txt_feature_path)
        print(f"All Txt features for {args.split} saved to {args.txt_feature_path} with shape {final_txt_features_tensor.shape}", flush=True)
    else:
        print("No Txt features to save.", flush=True)
    
    # new add mask operate
    if all_txt_masks_list:
        final_txt_masks_tensor = torch.stack(all_txt_masks_list)  # [num_texts, 77]
        torch.save(final_txt_masks_tensor, args.txt_mask_path)
        print(f"All Txt masks for {args.split} saved to {args.txt_mask_path} with shape {final_txt_masks_tensor.shape}", flush=True)
    else:
        print("No Txt masks to save.", flush=True)

    with open(args.link_json, 'w', encoding='utf-8') as f:
        json.dump(link_data, f, indent=4, ensure_ascii=False)

    print(f"--- Successfully saved features and link data for {args.split.upper()} split! ---", flush=True)
    print(f"Total PC features processed: {len(all_pc_features_list)}")
    print(f"Total Txt features processed: {len(all_txt_features_list)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract PointNet / PointNet++ features from Elephant dataset")
    
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use (e.g., cuda:0 or cpu)')
    parser.add_argument('--base_data_dir', type=str, help='Base directory of the original dataset.')
    parser.add_argument('--base_output_dir', type=str, default='./feature/Elephant', help='Base directory to save output features.')
    parser.add_argument('--link_save_dir', type=str, default='./save/', help='Directory to save the final link.json file.')
    
    parser.add_argument('--pc_model', type=str, default='pointnet', choices=['pointnet', 'pointnet++', 'DGCNN'], help='Point cloud encoder model to use.')
    parser.add_argument('--txt_model', type=str, default='CLIP', choices=['CLIP', 'BERT'], help='Text encoder model to use.')

    parser.add_argument('--save_PointNet', type=str, default='./save/PointNet/PointNet_best_model.pth', help='Path to pre-trained PointNet model weights.')
    parser.add_argument('--save_PointNet2', type=str, default='./save/PointNet2/PointNet2_best_model.pth', help='Path to pre-trained PointNet++ model weights.')
    parser.add_argument('--save_DGCNN', type=str, default='./save/DGCNN/DGCNN_best_model_scannet.pth', help='Path to the single pre-trained DGCNN model.')
    parser.add_argument('--save_CLIP', type=str, default='./save/CLIP', help='Path to the directory containing the saved CLIP model and processor files.')
    parser.add_argument('--save_BERT', type=str, default='./save/BERT', help='Path to the directory containing the saved BERT model and tokenizer files.')
    
    parser.add_argument('--input_dim', type=int, default=3, help='Input dimension for point cloud (e.g., 3 for XYZ).') # PointNet
    parser.add_argument('--output_dim', type=int, default=512, help='Output dimension for PointNet features.') # PointNet
    parser.add_argument('--feature_transform', type=bool, default=False, help='Whether to use feature transform in PointNet.') # PointNet
    parser.add_argument('--emb_dims', type=int, default=1024, metavar='N', help='Dimension of embeddings for DGCNN') # DGCNN
    parser.add_argument('--k', type=int, default=20, metavar='N', help='Num of nearest neighbors to use for DGCNN') # DGCNN
    parser.add_argument('--num_points', type=int, default=10000, help='Number of points to sample from each point cloud.')

    args = parser.parse_args()
    args.d_pcd = args.output_dim

    # --- Loop through train and test splits ---
    for split in ['train', 'test']:
        args.split = split

        args.caption_json = os.path.join(args.base_data_dir, f'Elephant_caption_{split}.json')
        args.pcd_dir = os.path.join(args.base_data_dir, f'pcd_normalize_{split}')

        output_dir = os.path.join(args.base_output_dir, split)
        args.txt_feature_path = os.path.join(output_dir, f'txt_features_{args.txt_model}.pt')
        args.pc_feature_path = os.path.join(output_dir, f'pc_features_{args.pc_model}.pt')
        args.txt_mask_path = os.path.join(output_dir, f'txt_masks_{args.txt_model}.pt')

        os.makedirs(args.link_save_dir, exist_ok=True)
        link_filename = f'Elephant_link_{split}.json'
        args.link_json = os.path.join(args.link_save_dir, link_filename)

        get_t3d_link(args)
