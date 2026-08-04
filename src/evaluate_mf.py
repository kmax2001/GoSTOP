import os
import hydra
import torch
import numpy as np
import pytorch_lightning as pl

from tqdm import tqdm

from config import CODE_ROOT
from util.data import TrackObserver, get_gt_corners
from script.benchmark import benchmark, benchmark_pl
from script.vis.vis_evaluate_result import make_video
import json
import time

def evaluate_mf(model, evaluate_name, cfg, result_path= None):
    pl.seed_everything(1234)

    os.system(f'mkdir -p {CODE_ROOT}/output/evaluate_result/{evaluate_name[:-16]}/{evaluate_name[-15:]}')

    data_module = hydra.utils.instantiate(cfg.data)
    data_module.setup()

    #evaluate_mf_split(model, data_module.train_dataloader(strict_order=True), evaluate_name, cfg, 'train')
    evaluate_mf_split(model, data_module.val_dataloader(strict_order=True), evaluate_name, cfg, 'test', result_path = result_path)

    
def evaluate_mf_split(model, dataloader, evaluate_name, cfg, split_name, result_path):
    model.eval()
    assert split_name in ['train', 'test']

    if split_name == 'train':
        num_tracks = cfg.data.n_train
    elif split_name == 'test':
        num_tracks = cfg.data.n_val

    with torch.no_grad():
        error_result = torch.zeros((num_tracks, cfg.max_unrolls, 2), dtype=torch.float32, device=model.device)
        error_result[:] = -1

        track_idx = 0
        import pdb; pdb.set_trace()
        for batch_dataloaders in tqdm(dataloader):
            time_forward = 0
            time_data = 0
            time_read = 0
            time_surface = 0
            time_after = 0
            time_for_x = 0
            time_for_xx = 0
            time_start = time.time()
            
            if isinstance(batch_dataloaders[0], list):
                batch_dataloaders = sum(batch_dataloaders, [])

            nb = len(batch_dataloaders)
            nt = len(batch_dataloaders)

            # Preparation
            for bl in batch_dataloaders:
                bl.auto_update_center = False
                # print(bl.seq_name, bl.track_idx)
            gt_track_data = [np.concatenate([np.zeros(bl.track_data_with_t.shape[0]).reshape(-1,1)+idx, bl.track_data_with_t],axis=1)
                                            for idx, bl in enumerate(batch_dataloaders)]
            gt_track_data = np.concatenate(gt_track_data, axis=0)
            gt_init = np.stack([bl.u_center_init for bl in batch_dataloaders])
            tracks_pred = TrackObserver(
                t_init=np.zeros(nt).reshape(-1,1), u_centers_init=gt_init
            )

            seq_names = [bl.seq_name.split("_")[-1] for bl in batch_dataloaders]
            seq_name = "_".join(seq_names)
            # Unroll network
            model.reset(nt)

            attn_mask = torch.zeros([nt, nt], device=model.device)
            for i_src in range(nt):
                # src_path = batch_dataloaders[i_src].track_path.split("/")[-3]
                src_path = batch_dataloaders[i_src].seq_name
                for i_target in range(nt):
                    # attn_mask[i_src, i_target] = src_path == batch_dataloaders[i_target].track_path.split("/")[-3]
                    attn_mask[i_src, i_target] = src_path == batch_dataloaders[i_target].seq_name
            attn_mask = (1 - attn_mask).bool()
            t = np.array([bl.index_multiplier*0.01*bl.time_idx for bl in batch_dataloaders])
            vis_arr = []

            time_preset = time.time()-time_start
            cnt = 0

            for i_unroll in range(cfg.max_unrolls):
                # Construct batched x and y for current timestep
                if model.pyramid:
                    x, xx, y, vis, not_end, patch_vis = [], [], [], [], [], []
                    time_start_data = time.time()
                    for bl in batch_dataloaders:
                        x_j, xx_j, y_j, vis_j, patch_vis_j, _, _, _ = bl.get_next_2_debug()
                        x.append(x_j)
                        xx.append(xx_j)
                        y.append(y_j)
                        vis.append(vis_j)
                        patch_vis.append(patch_vis_j)
                        time_read += bl.elapsed_dict["read"]
                        time_surface += bl.elapsed_dict["time_surface"]
                        time_after += bl.elapsed_dict["after"]
                        time_for_x += bl.elapsed_dict["for_x"]
                        time_for_xx += bl.elapsed_dict["for_xx"]

                    x = torch.cat(x, dim=0).to(model.device)
                    xx = torch.cat(xx, dim=0).to(model.device)
                    y = torch.cat(y, dim=0).to(model.device)
                    vis = torch.cat(vis, dim=0).to(model.device)
                    patch_vis = np.concatenate(patch_vis, axis=0)

                    # Inference
                    time_end_data = time.time()
                    time_data += time_end_data - time_start_data
                    y_hat = model.forward(x, xx, attn_mask)
                    time_forward += + time.time() - time_end_data 
                else:
                    x, y = [], []
                    for bl in batch_dataloaders:
                        x_j, y_j = bl.get_next()
                        x.append(x_j)
                        y.append(y_j)
                    x = torch.cat(x, dim=0).to(model.device)
                    y = torch.cat(y, dim=0).to(model.device)

                    # Inference
                    y_hat = model.forward(x, attn_mask)
                for j in range(nb):
                    batch_dataloaders[j].accumulate_y_hat(y_hat[j, :])

                cnt+=1
                centers = np.stack([bl.u_center for bl in batch_dataloaders],axis=0)
                t = np.array([bl.index_multiplier*0.01*bl.time_idx for bl in batch_dataloaders])
                vis = vis.cpu().numpy().reshape(-1)
                tracks_pred.add_observation(t, centers, mask = vis)
                vis_arr.append(patch_vis)

                # Accumulate losses
                # Pass predicted flow to dataloader
            # N, T, 2
            print(f"time_pre:{time_preset}, data_time: {time_data}, forward_time:{time_forward}, iter: {cnt}")
            print(f"time_read:{time_read/cnt}, time_surface: {time_surface/cnt}, time_after:{time_after/cnt}")
            print(f"for_x: {time_for_x/cnt}, for_xx:{time_for_xx/cnt}")
            if True:
                make_video(vis_arr, f'{CODE_ROOT}/vis/train_inorder/dt_{cfg.data.dt}/{seq_name}.mp4', fps=5)
            np.savetxt(f'{CODE_ROOT}/output/evaluate_result/{evaluate_name[:-16]}/{evaluate_name[-15:]}/pred_mf.txt',
                tracks_pred.track_data, 
                fmt= ["%i", "%.9f", "%i", "%i"],
                delimiter=" ",
            )
            MF_DATASETS = ["pred_mf"]

            metric = benchmark_pl(evaluate_name, MF_DATASETS, result_path=result_path, transform_p= "", track_gt = gt_track_data[:,:4])
            seq_str = [f"{bl.seq_name.split('_')[-1]}-{bl.track_idx}" for bl in batch_dataloaders]
            seq_str = "_".join(seq_str)
            metric["seq_name"] = seq_str
            # with open(f"{cfg.data.dt}_results.txt", "a") as f:
            #     f.write(json.dumps(metric)+"\n")
            