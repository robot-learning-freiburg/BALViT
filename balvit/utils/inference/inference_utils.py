'''
Adapted from R. Strudel et al.
https://github.com/rstrudel/segmenter

MIT License
Copyright (c) 2021 Robin Strudel
Copyright (c) INRIA
'''

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.ckdtree import cKDTree as kdtree


def resize(im, smaller_size):
    h, w = im.shape[2:]
    if h < w:
        ratio = w / h
        h_res, w_res = smaller_size, ratio * smaller_size
    else:
        ratio = h / w
        h_res, w_res = ratio * smaller_size, smaller_size
    if min(h, w) < smaller_size:
        im_res = F.interpolate(im, (int(h_res), int(w_res)), mode='bilinear')
    else:
        im_res = im
    return im_res


def sliding_window(arg, flip, window_size, window_stride):

    wsize_h, wsize_w = window_size
    smaller_size = wsize_h if wsize_h < wsize_w else wsize_w

    im = arg['im']
    im = resize(im, smaller_size)
    B, C, H, W = im.shape
    ws_h, ws_w = window_size
    
    windows = {'crop': [], 'anchors': []}
    h_anchors = torch.arange(0, H, window_stride[0])
    w_anchors = torch.arange(0, W, window_stride[1])
    h_anchors = [h.item() for h in h_anchors if h < H - ws_h] + [H - ws_h]
    w_anchors = [w.item() for w in w_anchors if w < W - ws_w] + [W - ws_w]
    for ha in h_anchors:
        for wa in w_anchors:
            window = im[:, :, ha : ha + ws_h, wa : wa + ws_w]
            windows['crop'].append(window)
            windows['anchors'].append((ha, wa))
    windows['flip'] = flip
    windows['shape'] = (H, W)
    return windows

def crop_bev(polar_grid_ind, polar_bev_xyz, w_min, w_max, w_full, grid_size_w):

        start_angle = np.ceil(w_min / w_full * grid_size_w).astype(int)
        end_angle = np.ceil(w_max / w_full * grid_size_w).astype(int)
            
        polar_mask = (start_angle <= polar_grid_ind[:, 1]) & (polar_grid_ind[:, 1] < end_angle)

        polar_bev_xyz = polar_bev_xyz[polar_mask]
        polar_grid_ind = polar_grid_ind[polar_mask]
        polar_grid_ind[:, 1] -= start_angle

        return polar_bev_xyz, polar_grid_ind, polar_mask

def crop_px_py(ha, ws_h, wa, ws_w, px, py, pxyz, pknn):
    px_crop = (px - wa) / ws_w 
    py_crop = (py - ha) / ws_h 
    
    valid = (px_crop >= 0) & (px_crop <= 1) & (py_crop >= 0) & (py_crop <= 1)
    px_crop = px_crop[valid]
    py_crop = py_crop[valid]
    pxyz_crop = pxyz[valid]
    map_ind = torch.arange(0, len(px), device=px.device)
    map_ind = map_ind[valid]
    tree = kdtree(pxyz_crop.cpu().numpy())
    _, knns = tree.query(pxyz_crop.cpu().numpy(), k=7)
    pknn_crop = torch.from_numpy(knns).to(pknn.device).long()

    px_crop = 2.0 * (px_crop - 0.5)
    py_crop = 2.0 * (py_crop  - 0.5)
    
    return px_crop, py_crop, pxyz_crop, pknn_crop, map_ind

def sliding_window_bev(arg, flip, window_size, window_stride, polar_grid_size):

    wsize_h, wsize_w = window_size
    smaller_size = wsize_h if wsize_h < wsize_w else wsize_w

    im = arg['im']
    im = resize(im, smaller_size)

    B, C, H, W = im.shape
    ws_h, ws_w = window_size
    
    px = ((arg['px'] / 2) + 0.5) * W
    py = ((arg['py'] / 2) + 0.5) * H
    pxyz = arg['pxyz']
    pknn = arg['pknn']
    
    compute_polar_org = False
    windows = {'crop': [], 'anchors': [], 'polar_xyz':[], 'polar_grid_ind':[], 'no_points':[], 'px':[], 'py':[], 'pxyz':[], 'pknn':[], 'num_points':[], 'map_ind':[]}
    if 'polar_xyz_org' in arg:
        windows['polar_xyz_org'] = []
        windows['polar_map_ind'] = []
        compute_polar_org = True    
        
    h_anchors = torch.arange(0, H, window_stride[0])
    w_anchors = torch.arange(0, W, window_stride[1])
    h_anchors = [h.item() for h in h_anchors if h < H - ws_h] + [H - ws_h]
    if len(h_anchors) > 1:
         raise ValueError("Not supported: BEV adapter with different windows in h-dimension!")
    w_anchors = [w.item() for w in w_anchors if w < W - ws_w] + [W - ws_w]
    for ha in h_anchors:
        for wa in w_anchors:
            window = im[:, :, ha : ha + ws_h, wa : wa + ws_w]
            bev, grid_indices, polar_mask = crop_bev(arg['polar_grid_ind'], arg['polar_xyz'], w_min=wa, w_max=wa + ws_w, w_full=W, grid_size_w=polar_grid_size[1])
            windows['crop'].append(window)
            windows['polar_xyz'].append(bev)
            windows['polar_grid_ind'].append(grid_indices)
            windows['no_points'].append(len(grid_indices))
            windows['anchors'].append((ha, wa))
            px_crop, py_crop, pxyz_crop, pknn_crop, map_ind = crop_px_py(ha, ws_h, wa, ws_w, px, py, pxyz, pknn)
            windows['px'].append(px_crop)
            windows['py'].append(py_crop)
            windows['pxyz'].append(pxyz_crop)
            windows['pknn'].append(pknn_crop)
            windows['num_points'].append(len(px_crop))
            windows['map_ind'].append(map_ind)
            if compute_polar_org:
                polar_map_ind = torch.arange(0, len(arg['polar_xyz_org']), device=px.device)
                windows['polar_xyz_org'].append(arg['polar_xyz_org'][polar_mask])
                windows['polar_map_ind'].append(polar_map_ind[polar_mask])
            
    windows['flip'] = flip
    windows['shape'] = (H, W)
    return windows


def merge_windows(windows, window_size, ori_shape):
    ws_h, ws_w = window_size
    im_windows = windows['seg_maps']
    anchors = windows['anchors']
    C = im_windows[0].shape[0]
    H, W = windows['shape']
    flip = windows['flip']

    logit = torch.zeros((C, H, W), device=im_windows.device)
    count = torch.zeros((1, H, W), device=im_windows.device)
    for window, (ha, wa) in zip(im_windows, anchors):
        logit[:, ha : ha + ws_h, wa : wa + ws_w] += window
        count[:, ha : ha + ws_h, wa : wa + ws_w] += 1
    logit = logit / count
    logit = F.interpolate(
        logit.unsqueeze(0),
        ori_shape,
        mode='bilinear')[0]
    
    if flip:
        logit = torch.flip(logit, (2,))
    return logit


def fuse_output_bev(output3d, bev_seg_maps, num_points, polar_grid_ind, threshold=0.9):
    start_point = 0
    grid_idx = 0
    bev_logits = []
    for num_points_i in num_points:
        end_point = start_point + num_points_i
        h_idx = polar_grid_ind[start_point:end_point, 0]
        w_idx = polar_grid_ind[start_point:end_point, 1]
        z_idx = polar_grid_ind[start_point:end_point, 2]
        bev_logits.append(bev_seg_maps[grid_idx][:, h_idx, w_idx, z_idx].permute(1, 0).unsqueeze(-1).unsqueeze(-1))
        grid_idx += 1
        start_point = end_point

    bev_logits = torch.cat(bev_logits)
    fused_logits = output3d.clone()
    lidar_conf = F.softmax(output3d, dim=1)
    bev_conf = F.softmax(bev_logits, dim=1)
    bev_max_indices = bev_conf.argmax(dim=1, keepdim=True)
    low_lidar_conf = lidar_conf.max(1)[0] < threshold
    high_bev_conf = bev_conf.max(1)[0] > threshold
    intersection = low_lidar_conf & high_bev_conf
    mask = intersection.unsqueeze(1)
    bev_max_values = bev_logits.gather(1, bev_max_indices)
    bev_logits[:, 0:1, :, :] = torch.where(mask, bev_max_values, bev_logits[:, 0:1, :, :])
    intersection = intersection.squeeze(1).squeeze(1)
    fused_logits[intersection] = bev_logits[intersection]
    return fused_logits


def merge_windows_bev(windows, window_size, ori_shape):
    ws_h, ws_w = window_size[:2]
    im_windows = windows['seg_maps']
    anchors = windows['anchors']
    C = im_windows[0].shape[0]
    H_rv, W_rv = windows['shape']
    H, W, Z = ori_shape
    flip = windows['flip']

    logit = torch.zeros((C, H, W, Z), device=im_windows[0].device)
    count = torch.zeros((1, H, W, Z), device=im_windows[0].device)
    for window, (ha, wa) in zip(im_windows, anchors):
        wa = int((wa / W_rv) * W)
        logit[:, ha : ha + ws_h, wa : wa + ws_w, ...] += window
        count[:, ha : ha + ws_h, wa : wa + ws_w, ...] += 1
    logit = logit / count

    if flip:
        logit = torch.flip(logit, (2,))
    return logit

def inference(
    model,
    args,
    ims_metas,
    ori_shape,
    window_size,
    window_stride,
    batch_size,
    use_knn=False,
    knn_args=None,
    use_kpconv=False,
    polar_grid_size=None):

    # window_size and window_stride have to be tuples or lists with two elements
    assert len(window_size) == len(window_stride) == 2
    bs = batch_size

    bev_angle_diff = np.ceil(
        window_size[1] / 
        ori_shape[1] * polar_grid_size[1]
        ).astype(int)
    bev_grid_size = (polar_grid_size[0], bev_angle_diff, polar_grid_size[2])
    # multiple batch size will not support flip
    seg_map = []
    flip = ims_metas['flip']

    num_points_start = 0
    num_points_end = 0
    crops, polar_grid_ind_crops, no_points_crops, polar_xyz_crops = None, None, None, None
    polar_xyz_org_crops, px_crops, py_crops, pxyz_crops = None, None, None, None
    crops_batch_ind = [0,]
    windows_bs = []
    map_ind_crops = []
    polar_map_ind_crops = []
    bev_seg_maps = []
    for bs_i in range(bs):
        # assert args['no_points'][bs_i] == args['num_points'][bs_i], "Not supported to have different number of points and num_points!"
        num_points_end = num_points_end + args['num_points'][bs_i]
        new_args = {
            'im': args['im'][bs_i:bs_i+1],
            'num_points': args['num_points'][bs_i:bs_i+1],
            'px': args['px'][num_points_start:num_points_end],
            'py': args['py'][num_points_start:num_points_end],
            'pknn': args['pknn'][num_points_start:num_points_end],
            'pxyz': args['pxyz'][num_points_start:num_points_end],
            'intermediate_features': args['intermediate_features']
        }
        
        if 'polar_xyz' in args:
            new_args['polar_xyz'] = args['polar_xyz'][num_points_start:num_points_end]
            new_args['polar_grid_ind'] = args['polar_grid_ind'][num_points_start:num_points_end]
            new_args['no_points'] = args['no_points'][bs_i:bs_i+1]
        
        if 'polar_xyz_org' in args:
            new_args['polar_xyz_org'] = args['polar_xyz_org'][num_points_start:num_points_end]

        num_points_start = num_points_end
        if 'polar_xyz' in args:
                windows = sliding_window_bev(new_args, flip, window_size=window_size, window_stride=window_stride, polar_grid_size=polar_grid_size)
        else:
                windows = sliding_window(new_args, flip, window_size, window_stride)
        if crops is None:
            crops = torch.stack(windows.pop('crop'))[:, 0] # shape = [n_windows, in_channels, wsize_h, wsize_w]
        else:
            crops = torch.cat([crops, torch.stack(windows.pop('crop'))[:, 0]])
        crops_batch_ind.append(crops.shape[0])
        
        if 'polar_xyz' in args:
            if polar_xyz_crops is None:
                polar_xyz_crops = torch.cat(windows.pop('polar_xyz'))
                polar_grid_ind_crops = torch.cat(windows.pop('polar_grid_ind'))
                no_points_crops = torch.tensor(windows.pop('no_points'))
            else:
                polar_xyz_crops = torch.cat([polar_xyz_crops, torch.cat(windows.pop('polar_xyz'))])
                polar_grid_ind_crops = torch.cat([polar_grid_ind_crops, torch.cat(windows.pop('polar_grid_ind'))])
                no_points_crops = torch.cat([no_points_crops, torch.tensor(windows.pop('no_points'))])
        else:
            polar_grid_ind_crops, no_points_crops, polar_xyz_crops = None, None, None

        if 'polar_xyz_org' in args:
            if polar_xyz_org_crops is None:
                polar_xyz_org_crops = torch.cat(windows.pop('polar_xyz_org'))
                px_crops = torch.cat(windows.pop('px'))
                py_crops = torch.cat(windows.pop('py'))
                pxyz_crops = torch.cat(windows.pop('pxyz'))
                pknn_crops = torch.cat(windows.pop('pknn'))
                num_points_crops = torch.tensor(windows.pop('num_points'))
                map_ind_crops.append(windows.pop('map_ind'))
                polar_map_ind_crops.append(windows.pop('polar_map_ind'))
            else:
                polar_xyz_org_crops = torch.cat([polar_xyz_org_crops, torch.cat(windows.pop('polar_xyz_org'))])
                px_crops = torch.cat([px_crops, torch.cat(windows.pop('px'))])
                py_crops = torch.cat([py_crops, torch.cat(windows.pop('py'))])
                pxyz_crops = torch.cat([pxyz_crops, torch.cat(windows.pop('pxyz'))])  
                pknn_crops = torch.cat([pknn_crops, torch.cat(windows.pop('pknn'))]) 
                num_points_crops = torch.cat([num_points_crops, torch.tensor(windows.pop('num_points'))])
                map_ind_crops.append(windows.pop('map_ind'))
                polar_map_ind_crops.append(windows.pop('polar_map_ind'))

        windows_bs.append(windows)
        
    with torch.no_grad():
        if use_kpconv and 'polar_xyz_org' in args: 
            seg_maps, bev_maps = model.forward_2d_features(crops, px=px_crops, py=py_crops, pxyz=pxyz_crops, polar_xyz=polar_xyz_crops, polar_xyz_org=polar_xyz_org_crops, polar_grid_ind=polar_grid_ind_crops, 
                                                    no_points=no_points_crops) # shape = [n_windows, d_decoder, wsize_h, wsize_w]
        elif use_kpconv and 'polar_xyz' in args:
            seg_maps = model.forward_2d_features(crops, polar_xyz=polar_xyz_crops, polar_grid_ind=polar_grid_ind_crops, 
                                                    no_points=no_points_crops) # shape = [n_windows, d_decoder, wsize_h, wsize_w]
        elif use_kpconv:
            seg_maps = model.forward_2d_features(crops,)
        else:
            seg_maps = model.forward(crops) # shape = [n_windows, n_classes, wsize_h, wsize_w]
    
    if isinstance(seg_maps, list):
        seg_maps = seg_maps[-1]
    if isinstance(bev_maps, list):
        bev_maps = bev_maps[-1]

    num_points_start = 0
    num_points_end = 0
    for bs_i in range(bs):
        windows = windows_bs[bs_i]
        windows['seg_maps'] = seg_maps[crops_batch_ind[bs_i]:crops_batch_ind[bs_i+1]]
        im_seg_map = merge_windows(windows, window_size, ori_shape) # shape = [n_classes or d_decoder, ori_shape[0], ori_shape[1]])
        windows['seg_maps'] = bev_maps[crops_batch_ind[bs_i]:crops_batch_ind[bs_i+1]]
        bev_seg_map = merge_windows_bev(windows, bev_grid_size, polar_grid_size) # shape = [n_classes or d_decoder, ori_shape[0], ori_shape[1]]
        bev_seg_maps.append(bev_seg_map)
        if use_knn:
            num_points_end = num_points_end + args['num_points'][bs_i]
            pred_argmax = im_seg_map.argmax(0)
            unproj_argmax = knn_args['knn_func'](
                knn_args['proj_depth'][bs_i],
                knn_args['uproj_depth'][num_points_start:num_points_end],
                pred_argmax,
                knn_args['uproj_x'][num_points_start:num_points_end],
                knn_args['uproj_y'][num_points_start:num_points_end],    
            )
            seg_map.append(unproj_argmax)
            num_points_start = num_points_end
        else:
            seg_map.append(im_seg_map)

    if not use_knn:
        seg_map = torch.stack(seg_map)
    else:
        seg_map = torch.cat(seg_map)
        
    output3d, new_output2d = model.kpclassifier(
                                seg_map, args['px'], args['py'], args['pxyz'], args['pknn'], args['num_points'])    

    output3d = fuse_output_bev(output3d, bev_seg_maps, args['num_points'], args['polar_grid_ind'])

    return output3d
