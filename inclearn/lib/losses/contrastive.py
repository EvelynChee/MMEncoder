"""
Author: Yonglong Tian (yonglong@mit.edu)
Date: May 07, 2020
"""
from __future__ import print_function

import torch
import torch.nn as nn

def normalize(x, dim=1, eps=1e-8):
    return x / (x.norm(dim=dim, keepdim=True) + eps)

def sup_con(features, labels=None, mask=None, temperature=0.07, base_temperature=0.07, contrast_mode='all'): #, base_temperature=0.5):        
    device = (torch.device('cuda')
              if features.is_cuda
              else torch.device('cpu'))
    
    if len(features.shape) < 3:
        raise ValueError('`features` needs to be [bsz, n_views, ...],'
                         'at least 3 dimensions are required')
    if len(features.shape) > 3:
        features = features.view(features.shape[0], features.shape[1], -1)

    batch_size = features.size(0)
    if labels is not None and mask is not None:
        raise ValueError('Cannot define both `labels` and `mask`')
    elif labels is None and mask is None:
        mask = torch.eye(batch_size, dtype=torch.float32).to(device)
    elif labels is not None:
        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError('Num of labels does not match num of features')
        mask = torch.eq(labels, labels.T).float().to(device)
    else:
        mask = mask.float().to(device)

    contrast_count = features.shape[1]
    contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
    if contrast_mode == 'one':
        anchor_feature = features[:, 0]
        anchor_count = 1
    elif contrast_mode == 'all':
        anchor_feature = contrast_feature
        anchor_count = contrast_count
    else:
        raise ValueError('Unknown mode: {}'.format(contrast_mode))

    # compute logits
    anchor_dot_contrast = torch.div(
        torch.matmul(anchor_feature, contrast_feature.T),
        temperature)
    # for numerical stability
    logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
    logits = anchor_dot_contrast - logits_max.detach()

    # tile mask
    mask = mask.repeat(anchor_count, contrast_count)
    # mask-out self-contrast cases
    logits_mask = torch.scatter(
        torch.ones_like(mask),
        1,
        torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
        0
    )
    mask = mask * logits_mask
    
    # compute log_prob
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
    
    # compute mean of log-likelihood over positive
    mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

    # loss
    loss = - (temperature / base_temperature) * mean_log_prob_pos
    loss = loss.view(anchor_count, batch_size).mean()

    return loss


# +
def multi_sup_con_current(features, curr_task_mask, labels, temperature=0.07, base_temperature=0.07, contrast_mode='all'): #, base_temperature=0.5):        
    device = (torch.device('cuda')
              if features.is_cuda
              else torch.device('cpu'))
    
    if len(features.shape) < 3:
        raise ValueError('`features` needs to be [bsz, n_views, ...],'
                         'at least 3 dimensions are required')
    if len(features.shape) > 3:
        features = features.view(features.shape[0], features.shape[1], -1)

    batch_size = features.size(0)
    if labels.shape[0] != batch_size:
        raise ValueError('Num of labels does not match num of features')

    contrast_count = features.shape[1]
    contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
    if contrast_mode == 'one':
        anchor_feature = features[:, 0]
        anchor_count = 1
    elif contrast_mode == 'all':
        anchor_feature = contrast_feature
        anchor_count = contrast_count
    else:
        raise ValueError('Unknown mode: {}'.format(contrast_mode))

    # compute logits
    anchor_dot_contrast = torch.div(
        torch.matmul(anchor_feature, contrast_feature.T),
        temperature)
    # for numerical stability
    logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
    logits = anchor_dot_contrast - logits_max.detach()

    # mask-out self-contrast cases
    logits_mask = torch.scatter(
        torch.ones(batch_size*anchor_count, batch_size*contrast_count).to(device),
        1,
        torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
        0
    )
    
    # compute log_prob
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
    
    n_cls = labels.shape[1]
    log_prob = log_prob.unsqueeze(dim=0).repeat(n_cls,1,1)
    logits_mask = logits_mask.unsqueeze(dim=0).repeat(n_cls,1,1)
     
    mask = torch.matmul(labels.T.unsqueeze(dim=2), labels.T.unsqueeze(dim=1)).repeat(1, anchor_count, contrast_count)  # [n_cls, bs, bs]
    mask = mask * logits_mask
    mask_denom = mask.sum(dim=2)
    mask_denom = mask_denom.masked_fill(mask_denom == 0, 1)
    
    mean_log_prob_pos = (log_prob*mask).sum(2)/mask_denom #torch.where(mask.sum(dim=2)!=0, (log_prob*mask).sum(2)/mask.sum(dim=2), 0) 
    mean_log_prob_pos = mean_log_prob_pos.sum(dim=0)
    loss = - (temperature / base_temperature) * mean_log_prob_pos
    
#     # compute mean of log-likelihood over positive
#     loss = 0
#     for cls in range(labels.shape[1]):
#         mask = torch.matmul(labels[:,cls:cls+1], labels[:,cls:cls+1].T).float().to(device)
#         mask = mask.repeat(anchor_count, contrast_count)
#         mask = mask * logits_mask
                
#         mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)        
#         mean_log_prob_pos[mask.sum(1)==0] = 0
        
#         # loss
#         loss += - (temperature / base_temperature) * mean_log_prob_pos
    
    curr_task_mask = curr_task_mask.long().to(device)    
    loss = curr_task_mask * loss.view(anchor_count, batch_size)

    loss = loss.sum() / (curr_task_mask.unsqueeze(dim=1) * labels).repeat(anchor_count, 1).sum()
    
    return loss


# -

def sup_con_current(features, curr_task_mask, labels=None, mask=None, temperature=0.07, base_temperature=0.07, contrast_mode='all'): #, base_temperature=0.5):        
    device = (torch.device('cuda')
              if features.is_cuda
              else torch.device('cpu'))
    
    if len(features.shape) < 3:
        raise ValueError('`features` needs to be [bsz, n_views, ...],'
                         'at least 3 dimensions are required')
    if len(features.shape) > 3:
        features = features.view(features.shape[0], features.shape[1], -1)

    batch_size = features.size(0)
    if labels is not None and mask is not None:
        raise ValueError('Cannot define both `labels` and `mask`')
    elif labels is None and mask is None:
        mask = torch.eye(batch_size, dtype=torch.float32).to(device)
    elif labels is not None:
        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError('Num of labels does not match num of features')
        mask = torch.eq(labels, labels.T).float().to(device)
    else:
        mask = mask.float().to(device)

    contrast_count = features.shape[1]
    contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
    if contrast_mode == 'one':
        anchor_feature = features[:, 0]
        anchor_count = 1
    elif contrast_mode == 'all':
        anchor_feature = contrast_feature
        anchor_count = contrast_count
    else:
        raise ValueError('Unknown mode: {}'.format(contrast_mode))

    # compute logits
    anchor_dot_contrast = torch.div(
        torch.matmul(anchor_feature, contrast_feature.T),
        temperature)
    # for numerical stability
    logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
    logits = anchor_dot_contrast - logits_max.detach()

    # tile mask
    mask = mask.repeat(anchor_count, contrast_count)
    # mask-out self-contrast cases
    logits_mask = torch.scatter(
        torch.ones_like(mask),
        1,
        torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
        0
    )
    mask = mask * logits_mask
    
    # compute log_prob
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
    
    # compute mean of log-likelihood over positive
    mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

    # loss
    loss = - (temperature / base_temperature) * mean_log_prob_pos
    
    curr_task_mask = curr_task_mask.long().to(device)
    loss = curr_task_mask * loss.view(anchor_count, batch_size)

    loss = loss.mean()
    
    return loss


def cross_domain_sup_con(features, labels=None, domains=None, mask=None, 
                         temperature=0.07, base_temperature=0.07, loss_form='dotprod', contrast_mode='all', eps=1e-6): #):        
    device = (torch.device('cuda')
              if features.is_cuda
              else torch.device('cpu'))

    if len(features.shape) < 3:
        raise ValueError('`features` needs to be [bsz, n_views, ...],'
                         'at least 3 dimensions are required')
    if len(features.shape) > 3:
        features = features.view(features.shape[0], features.shape[1], -1)

    batch_size = features.shape[0]
    if labels is not None and mask is not None:
        raise ValueError('Cannot define both `labels` and `mask`')
    elif labels is None and mask is None:
        mask = torch.eye(batch_size, dtype=torch.float32).to(device)
    elif labels is not None and domains is None:
        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError('Num of labels does not match num of features')
        mask = torch.eq(labels, labels.T).float().to(device)
    elif labels is not None and domains is not None:
        labels = labels.contiguous().view(-1, 1)
        domains = domains.contiguous().view(-1, 1)
        if not all([labels.shape[0] == batch_size, 
                    labels.shape[0] == domains.shape[0],
                    batch_size == domains.shape[0]]):
            raise ValueError('Label, domain, feature nums not match.')
        label_mask = torch.eq(labels, labels.T).to(device)
        domain_mask = torch.eq(domains, domains.T).to(device)
        mask = torch.logical_xor(label_mask, domain_mask).float()
    else:
        mask = mask.float().to(device)

    contrast_count = features.shape[1]
    contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
    if contrast_mode == 'one':
        anchor_feature = features[:, 0]
        anchor_count = 1
    elif contrast_mode == 'all':
        anchor_feature = contrast_feature
        anchor_count = contrast_count
    else:
        raise ValueError('Unknown mode: {}'.format(contrast_mode))

    # compute logits
    if loss_form == 'dotprod':
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            temperature)
    elif loss_form == 'l2':
        dot_prod = torch.matmul(anchor_feature, contrast_feature.T)
        anchor_sq = torch.sum(anchor_feature ** 2, dim=-1, keepdim=True)
        contrast_sq = torch.sum(contrast_feature ** 2, dim=-1, keepdim=True)
        anchor_dot_contrast = torch.div(
            2 * dot_prod - anchor_sq - contrast_sq.T,
            temperature)
    # for numerical stability
    logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
    logits = anchor_dot_contrast - logits_max.detach()

    # tile mask
    mask = mask.repeat(anchor_count, contrast_count)
    # mask-out self-contrast cases
    logits_mask = torch.scatter(
        torch.ones_like(mask),
        1,
        torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
        0
    )
    mask = mask * logits_mask

    # compute log_prob
    exp_logits = torch.exp(logits) * logits_mask
    # add eps to avoid the numerical instability.
    # log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + eps)

    # compute mean of log-likelihood over positive
    # add eps to avoid the numerical instability.
    # mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
    mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + eps)

    # loss
    loss = - (temperature / base_temperature) * mean_log_prob_pos
    loss = loss.view(anchor_count, batch_size).mean() 

    assert not torch.isnan(loss) and not torch.isinf(loss)

    return loss
