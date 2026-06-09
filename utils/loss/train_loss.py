import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from einops import reduce

class TrainLoss(nn.Module):
    """
    https://github.com/facebookresearch/detr/blob/3af9fa878e73b6894ce3596450a8d9b89d918ca9/models/matcher.py#L12
    """
    def __init__(self,
                 criterion:torch.nn.Module, scene_criterion:torch.nn.Module, num_action_classes:int, slot_matching_method='matching',
                 scene_loss_weight=2000, mask_prediction_loss_weight=1, mask_distill_loss_weight=3, use_scene=True,
                 use_entropy=False, entropy_loss_weight=1.0, ramp_epochs=10, action_only_matching=False):
        super().__init__()
        self.criterion = criterion
        self.scene_criterion = scene_criterion
        self.num_action_classes = num_action_classes
        self.num_scene_classes = 365
        self.slot_matching_method = slot_matching_method
        self.mask_prediction_loss_weight = mask_prediction_loss_weight
        self.mask_distill_loss_weight = mask_distill_loss_weight
        self.scene_loss_weight = scene_loss_weight
        self.use_scene = use_scene
        self.use_entropy = use_entropy
        self.entropy_loss_weight = entropy_loss_weight
        self.ramp_epochs = ramp_epochs
        self.action_only_matching = action_only_matching
        print(f'use_scene : {self.use_scene}')
        print(f'scene_loss_weight : {self.scene_loss_weight}')
        print(f'mask_prediction_loss_weight : {self.mask_prediction_loss_weight}')
        print(f'mask_distill_loss_weight : {self.mask_distill_loss_weight}')
        print(f'use_entropy : {self.use_entropy}')
        if self.use_entropy:
            print(f'entropy_loss_weight : {self.entropy_loss_weight}')
            print(f'ramp_epochs : {self.ramp_epochs}')
            print(f'action_only_matching : {self.action_only_matching}')
    
    def forward(self, model, student_output, teacher_outputs, target, fg_mask=None, current_epoch=0):
        if self.slot_matching_method == 'hard_select':
            _, (action_output, _, attn), (slots_head, slots, mask_predictions) = student_output
            bs = target.shape[0]
            device = action_output.device
            dtype = action_output.dtype
            num_latent = int(slots_head.shape[0] / bs)
            num_head = attn.size(0) // bs
            attn = reduce(attn, '(bs num_head) num_latent dim -> bs num_latent dim', 'mean', num_head=num_head)
            mask_predictions = mask_predictions.reshape(bs,num_latent, -1)

            slots_head = slots_head.reshape(bs, num_latent, -1)

            action_loss = F.cross_entropy(slots_head[:, 0], target)
            if self.use_scene:
                _, teacher_scene_logit = teacher_outputs
                scene_target = torch.argmax(teacher_scene_logit, dim=1)
                var = teacher_scene_logit.min() - float(1)
                inf_tensor = torch.full((scene_target.size(0), self.num_action_classes), var, device=device)
                teacher_scene_logit = torch.cat([inf_tensor, teacher_scene_logit], dim=1)
                scene_loss = F.kl_div(
                    F.log_softmax(slots_head[:, 1], dim=-1),
                    F.log_softmax(teacher_scene_logit, dim=-1),
                    reduction='batchmean',
                    log_target=True
                    ) * 4
            else:
                scene_loss = torch.tensor(0.0, device=device, dtype=dtype)

            if fg_mask is not None:
                fg_mask_flat, fg_masks_per_frames = fg_mask
                fg_mask_flat = fg_mask_flat.half() if fg_mask_flat.dtype != torch.float16 else fg_mask_flat
                fg_masks_per_frames = fg_masks_per_frames.half() if fg_masks_per_frames.dtype != torch.float16 else fg_masks_per_frames
                mask_distill_loss = F.mse_loss(attn[:, 0], fg_masks_per_frames) * self.mask_distill_loss_weight
                mask_prediction_loss = F.binary_cross_entropy_with_logits(
                    mask_predictions[:, 0],
                    fg_mask_flat
                ) * self.mask_prediction_loss_weight
            else:
                mask_distill_loss = torch.tensor(0.0, device=device, dtype=dtype)
                mask_prediction_loss = torch.tensor(0.0, device=device, dtype=dtype)

            # cosine loss
            slots = slots.reshape(bs, num_latent, -1)
            normed_slots = F.normalize(slots, p=2, dim=2)
            cosine_sim_matrix = torch.bmm(normed_slots, normed_slots.transpose(1, 2))
            identity = torch.eye(cosine_sim_matrix.size(1)).to(cosine_sim_matrix.device)
            cosine_sim_matrix = cosine_sim_matrix * (1 - identity)
            cosine_loss = (F.relu(cosine_sim_matrix).sum(dim=(1,2)) / (cosine_sim_matrix.size(1) * (cosine_sim_matrix.size(1) - 1))).mean()

            total_loss = action_loss + scene_loss + mask_distill_loss + mask_prediction_loss + cosine_loss
            return total_loss, \
                action_output, \
                {'action_loss':action_loss.item(),
                'scene_loss':scene_loss.item(),
                'mask_distill_loss':mask_distill_loss.item(),
                'mask_prediction_loss':mask_prediction_loss.item(),
                'cosine_loss':cosine_loss.item()}


        elif self.slot_matching_method == 'matching':
            # slot_action_head : (bs x num_slots) x action_classes
            # slots_scene_head : (bs x num_slots) x scene_classes
            _, (action_output, _, attn), (slots_head, slots, mask_predictions) = student_output
            device = slots_head.device
            dtype = slots_head.dtype

            bs = target.shape[0]
            num_latent = int(slots_head.shape[0] / bs)
            num_head = attn.size(0) // bs

            # attn mean per head
            attn = reduce(attn, '(bs num_head) num_latent dim -> bs num_latent dim', 'mean', num_head=num_head)
            mask_predictions = mask_predictions.reshape(bs,num_latent, -1)

            slots_head_sfmax = slots_head.softmax(-1)
            all_indices = []

            if self.use_scene:
                _, teacher_scene_logit = teacher_outputs
                scene_target = torch.argmax(teacher_scene_logit, dim=1)
                var = teacher_scene_logit.min() - float(1)
                inf_tensor = torch.full((scene_target.size(0), self.num_action_classes), var, device=device)
                teacher_scene_logit = torch.cat([inf_tensor, teacher_scene_logit], dim=1)
                scene_target += self.num_action_classes

                for i in range(bs):
                    cost_action_class = -slots_head_sfmax[i*num_latent:(i+1)*num_latent, target[i]]
                    cost_scene_class = -slots_head_sfmax[i*num_latent:(i+1)*num_latent, scene_target[i]]
                    combined_cost = torch.cat([cost_action_class.unsqueeze(-1), cost_scene_class.unsqueeze(-1)], dim=1)
                    combined_cost = torch.nan_to_num(combined_cost, nan=0.0, posinf=1e4, neginf=-1e4)
                    indices = linear_sum_assignment(combined_cost.detach().cpu())
                    all_indices.append(indices)
            elif self.use_entropy:
                num_classes = slots_head_sfmax.shape[-1]
                log_C = math.log(num_classes)
                # compute entropy in fp32 to avoid log(0) = -inf underflow in fp16
                slots_head_sfmax_f32 = slots_head.float().softmax(-1)

                if self.action_only_matching:
                    # Hungarian matching using action score only
                    for i in range(bs):
                        cost_action = -slots_head_sfmax_f32[i*num_latent:(i+1)*num_latent, target[i]]
                        cost_matrix = cost_action.detach().cpu().unsqueeze(-1)  # [num_latent, 1]
                        row_ind, _ = linear_sum_assignment(cost_matrix)
                        action_slot = int(row_ind[0])
                        bg_slots = [s for s in range(num_latent) if s != action_slot]
                        rows = [action_slot] + bg_slots
                        cols = [0] + [1] * len(bg_slots)
                        all_indices.append((rows, cols))
                else:
                    raw_entropy = -(slots_head_sfmax_f32 * (slots_head_sfmax_f32 + 1e-8).log()).sum(-1)  # [bs*num_latent]
                    entropy_norm = raw_entropy / log_C

                    for i in range(bs):
                        cost_action = -slots_head_sfmax_f32[i*num_latent:(i+1)*num_latent, target[i]]
                        cost_bg     = -entropy_norm[i*num_latent:(i+1)*num_latent]
                        combined_cost = torch.stack([cost_action, cost_bg], dim=1)  # [num_latent, 2]
                        combined_cost = torch.nan_to_num(combined_cost, nan=0.0, posinf=1e4, neginf=-1e4)
                        indices = linear_sum_assignment(combined_cost.detach().cpu())
                        all_indices.append(indices)
            else:
                for i in range(bs):
                    cost_action_class = -slots_head_sfmax[i*num_latent:(i+1)*num_latent, target[i]]
                    action_slot_idx = int(cost_action_class.argmin().item())
                    all_indices.append((
                        torch.tensor([action_slot_idx], dtype=torch.int64),
                        torch.tensor([0], dtype=torch.int64)
                    ))

            # Convert the list of indices into the desired format
            all_indices = [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in all_indices]

            action_loss = torch.tensor([0],device=device, dtype=dtype)
            scene_loss = torch.tensor([0],device=device, dtype=dtype)
            entropy_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            selected_slots = []
            action_logit = []
            slots_head = slots_head.view(bs,num_latent,-1)

            if self.use_entropy:
                num_patches = attn.shape[-1]  # T_t * H_t * W_t
                log_N = math.log(num_patches)
                # entropy_ramp: 0 → 1 linearly over ramp_epochs, then fixed at 1
                entropy_ramp = min(1.0, current_epoch / max(self.ramp_epochs, 1))

            if fg_mask is not None:
                fg_mask_flat, fg_masks_per_frames = fg_mask
                fg_mask_flat = fg_mask_flat.half() if fg_mask_flat.dtype != torch.float16 else fg_mask_flat
                fg_masks_per_frames = fg_masks_per_frames.half() if fg_masks_per_frames.dtype != torch.float16 else fg_masks_per_frames
            else:
                fg_mask_flat, fg_masks_per_frames = None, None

            mask_prediction_loss = torch.tensor([0], device=device, dtype=dtype)
            mask_distill_loss = torch.tensor([0], device=device, dtype=dtype)

            for batch_idx, (slot_indices, label_indices) in enumerate(all_indices):
                for s_idx, l_idx in zip(slot_indices, label_indices):
                    if l_idx == 0:  # action
                        if fg_masks_per_frames is not None:
                            mask_distill_loss += F.mse_loss(attn[batch_idx, s_idx], fg_masks_per_frames[batch_idx]) * self.mask_distill_loss_weight
                            mask_prediction_loss += F.binary_cross_entropy_with_logits(
                                mask_predictions[batch_idx, s_idx],
                                fg_mask_flat[batch_idx]
                            ) * self.mask_prediction_loss_weight
                        action_loss += F.cross_entropy(slots_head[batch_idx, s_idx], target[batch_idx])
                        action_logit.append(slots_head[batch_idx, s_idx])
                        selected_slots.append((batch_idx, int(s_idx)))

                        if self.use_entropy:
                            # minimize H(action_slot attention): push toward spatially focused
                            attn_prob = F.softmax(attn[batch_idx, s_idx].float(), dim=-1)
                            H_spatial = -(attn_prob * (attn_prob + 1e-8).log()).sum()
                            entropy_loss = entropy_loss + H_spatial

                    elif l_idx == 1:  # scene (use_scene=True) or background (use_entropy=True)
                        if self.use_scene:
                            if self.scene_criterion == "CE":
                                scene_loss += F.cross_entropy(slots_head[batch_idx, s_idx], scene_target[batch_idx])

                            elif self.scene_criterion == "KL":
                                scene_loss += F.kl_div(
                                    F.log_softmax(slots_head[batch_idx, s_idx], dim=-1),
                                    F.log_softmax(teacher_scene_logit[batch_idx], dim=-1),
                                    reduction='batchmean',
                                    log_target=True
                                    ) * self.scene_loss_weight

                        elif self.use_entropy:
                            # minimize (log_N - H(bg_slot attention)): push toward spatially broad
                            attn_prob = F.softmax(attn[batch_idx, s_idx].float(), dim=-1)
                            H_spatial = -(attn_prob * (attn_prob + 1e-8).log()).sum()
                            entropy_loss = entropy_loss + (log_N - H_spatial)

                        selected_slots.append((batch_idx, int(s_idx)))

            action_loss /= bs
            scene_loss /= bs
            mask_prediction_loss /= bs
            mask_distill_loss /= bs

            if self.use_entropy:
                # scale: raw H ∈ [0, log_C], same order as CE loss → entropy_loss_weight=1.0 gives similar magnitude
                entropy_loss = entropy_loss / bs * entropy_ramp * self.entropy_loss_weight

            slots = slots.reshape(bs,num_latent, -1)
            normed_slots = F.normalize(slots, p=2, dim=2)
            cosine_sim_matrix = torch.bmm(normed_slots, normed_slots.transpose(1, 2))
            identity = torch.eye(cosine_sim_matrix.size(1)).to(cosine_sim_matrix.device)
            cosine_sim_matrix = cosine_sim_matrix * (1 - identity)
            cosine_loss = (F.relu(cosine_sim_matrix).sum(dim=(1,2)) / (cosine_sim_matrix.size(1) * (cosine_sim_matrix.size(1) - 1))).mean()

            total_loss = action_loss + scene_loss + cosine_loss + mask_prediction_loss + mask_distill_loss + entropy_loss.to(dtype)
            return total_loss, \
                torch.stack(action_logit), \
                {'action_loss':action_loss.item(),
                'scene_loss':scene_loss.item(),
                'cosine_loss':cosine_loss.item(),
                'mask_prediction_loss':mask_prediction_loss.item(),
                'mask_distill_loss':mask_distill_loss.item(),
                'entropy_loss':entropy_loss.item()}