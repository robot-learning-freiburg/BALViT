import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter


class BEVPointNet(nn.Module):
    def __init__(
            self,
            feat_dim: int,
            out_feat_dim: int,
            polar_grid_size: tuple,
            max_num_points_to_encode: int = 256,
    ):
        self.feat_dim = feat_dim
        self.out_feat_dim = out_feat_dim
        self.polar_grid_size = polar_grid_size  # (r, angle, z)
        self.max_points = max_num_points_to_encode

        super().__init__()

        self.pointnet = nn.Sequential(
            nn.BatchNorm1d(self.feat_dim),

            nn.Linear(self.feat_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            nn.Linear(256, self.out_feat_dim),
        )

        # self.feat_compression = nn.Sequential(
        #     nn.Linear(self.out_feat_dim, self.out_feat_dim // 4),
        #     nn.ReLU())

    def forward(self, point_feat, indices, no_points):
        batch_size = len(no_points)
        device = point_feat.device
        
        # concat all indices
        cat_pt_ind = []
        for i in range(batch_size):
            if i == 0:
                cat_pt_ind.append(F.pad(indices[:no_points[i]], (1, 0), 'constant', value=i))
            else:
                cat_pt_ind.append(F.pad(indices[no_points[i-1]: no_points[i-1] + no_points[i]], (1, 0), 'constant', value=i))         
        cat_pt_ind = torch.cat(cat_pt_ind, dim=0)   # [ [in_batch_id, grid_x, grid_y], ... ]
        
        num_points = cat_pt_ind.shape[0]

        # shuffle the data
        shuffled_indices = torch.randperm(num_points, device=device)
        cat_pt_feat = point_feat[shuffled_indices, :]
        cat_pt_ind = cat_pt_ind[shuffled_indices]

        # unique grid indice
        unq, unq_inv, unq_count = torch.unique(cat_pt_ind, return_inverse=True, return_counts=True, dim=0)
        unq = unq.type(torch.int64)

        # randomly subsample points within each grid, up to max_points TODO sub-sample them farthest
        group_indice = grp_range_torch(unq_count, device)[torch.argsort(torch.argsort(unq_inv))]
        remain_indices = group_indice < self.max_points
        cat_pt_feat = cat_pt_feat[remain_indices, :]
        cat_pt_ind = cat_pt_ind[remain_indices]  

        unq_inv = unq_inv[remain_indices]
        unq_count = torch.clamp(unq_count, max=self.max_points)

        # process feature
        processed_cat_pt_feat = self.pointnet(cat_pt_feat)
        pooled_cat_pt_feat = torch_scatter.scatter_max(processed_cat_pt_feat, unq_inv, dim=0)[0]

        # feature compression
        # compressed_cat_pt_feat = self.feat_compression(pooled_cat_pt_feat)
        compressed_cat_pt_feat = pooled_cat_pt_feat

        # reshape
        output_data_dim = (
            batch_size,
            self.polar_grid_size[0],
            self.polar_grid_size[1],
            self.out_feat_dim # // 4
        )
        output_data = torch.zeros(output_data_dim, device=device)
        output_data[unq[:,0], unq[:,1], unq[:,2], :] = compressed_cat_pt_feat
        output_data = output_data.permute(0,3,1,2)

        return output_data
    

def grp_range_torch(a, dev):
    idx = torch.cumsum(a,0)
    id_arr = torch.ones(idx[-1], dtype=torch.int64, device=dev)
    id_arr[0] = 0
    id_arr[idx[:-1]] = -a[:-1]+1
    return torch.cumsum(id_arr, 0)
