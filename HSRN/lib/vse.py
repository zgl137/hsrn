""" Building on the top of VSE model"""
import numpy as np
import os
import torch
import torch.nn as nn
import math
import torch.nn.functional as F

import torch.nn.init
import torch.backends.cudnn as cudnn
from torch.nn.utils import clip_grad_norm_

from lib.encoders import get_image_encoder, get_text_encoder
from lib.loss import ContrastiveLoss

import logging

logger = logging.getLogger(__name__)


def logging_func(log_file, message):
    with open(log_file, 'a') as f:
        f.write(message)
    f.close()

def l1norm(X, dim, eps=1e-8):
    """L1-normalize columns of X"""
    norm = torch.abs(X).sum(dim=dim, keepdim=True) + eps
    X = torch.div(X, norm)
    return X

def l2norm(X, dim=-1, eps=1e-8):
    """L2-normalize columns of X"""
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps
    X = torch.div(X, norm)
    return X


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    """Returns cosine similarity between x1 and x2, computed along dim."""
    w12 = torch.sum(x1 * x2, dim)
    w1 = torch.norm(x1, 2, dim)
    w2 = torch.norm(x2, 2, dim)
    return (w12 / (w1 * w2).clamp(min=eps)).squeeze()


def get_relation(query, context, smooth=9., eps=1e-8):
    batch_size_q, queryL = query.size(0), query.size(1)
    batch_size, sourceL = context.size(0), context.size(1)

    # Get attention
    queryT = torch.transpose(query, 1, 2)
    attn = torch.bmm(context, queryT)
    query_norm = torch.norm(query, p=2, dim=2).repeat(1, queryL).view(batch_size_q, queryL, queryL).clamp(min=1e-8)
    source_norm = torch.norm(context, p=2, dim=2).repeat(1, sourceL).view(batch_size_q, sourceL, sourceL).clamp(
        min=1e-8)
    attn = torch.div(attn, query_norm)
    attn = torch.div(attn, source_norm)

    return attn


class GraphReasoning(nn.Module):
    """
    Perform the similarity graph reasoning with a full-connected graph
    Args: - sim_emb: global and local alignments, shape: (batch_size, L+1, 256)
    Returns; - sim_sgr: reasoned graph nodes after several steps, shape: (batch_size, L+1, 256)
    """

    def __init__(self, sim_dim):
        super(GraphReasoning, self).__init__()

        self.graph_query_w = nn.Linear(sim_dim, sim_dim)
        self.graph_key_w = nn.Linear(sim_dim, sim_dim)
        self.sim_graph_w = nn.Linear(sim_dim, sim_dim)
        self.relu = nn.ReLU()

        self.init_weights()

    def forward(self, sim_emb):
        sim_query = self.graph_query_w(sim_emb)
        sim_key = self.graph_key_w(sim_emb)
        sim_edge = torch.softmax(torch.bmm(sim_query, sim_key.permute(0, 2, 1)), dim=-1)
        sim_sgr = torch.bmm(sim_edge, sim_emb)
        sim_sgr = self.relu(self.sim_graph_w(sim_sgr))
        return sim_sgr

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class TextSA(nn.Module):
    """
    Build global text representations by self-attention.
    Args: - local: local word embeddings, shape: (batch_size, L, 1024)
          - raw_global: raw text by averaging words, shape: (batch_size, 1024)
    Returns: - new_global: final text by self-attention, shape: (batch_size, 1024).
    """

    def __init__(self, embed_dim, dropout_rate):
        super(TextSA, self).__init__()

        self.embedding_local = nn.Sequential(nn.Linear(embed_dim, embed_dim),
                                             nn.Tanh(), nn.Dropout(dropout_rate))
        self.embedding_global = nn.Sequential(nn.Linear(embed_dim, embed_dim),
                                              nn.Tanh(), nn.Dropout(dropout_rate))
        self.embedding_common = nn.Sequential(nn.Linear(embed_dim, 1))

        self.init_weights()
        self.softmax = nn.Softmax(dim=1)

    def init_weights(self):
        for embeddings in self.children():
            for m in embeddings:
                if isinstance(m, nn.Linear):
                    r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                    m.weight.data.uniform_(-r, r)
                    m.bias.data.fill_(0)
                elif isinstance(m, nn.BatchNorm1d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()

    def forward(self, local, raw_global):
        # compute embedding of local words and raw global text
        l_emb = self.embedding_local(local)
        g_emb = self.embedding_global(raw_global)

        # compute the normalized weights, shape: (batch_size, L)
        g_emb = g_emb.unsqueeze(1).repeat(1, l_emb.size(1), 1)
        common = l_emb.mul(g_emb)
        weights = self.embedding_common(common).squeeze(2)
        weights = self.softmax(weights)

        # compute final text, shape: (batch_size, 1024)
        new_global = (weights.unsqueeze(2) * local).sum(dim=1)
        new_global = l2norm(new_global, dim=-1)

        return new_global


class VisualSA(nn.Module):
    """
    Build global image representations by self-attention.
    Args: - local: local region embeddings, shape: (batch_size, 36, 1024)
          - raw_global: raw image by averaging regions, shape: (batch_size, 1024)
    Returns: - new_global: final image by self-attention, shape: (batch_size, 1024).
    """

    def __init__(self, embed_dim, dropout_rate, num_region):
        super(VisualSA, self).__init__()

        self.embedding_local = nn.Sequential(nn.Linear(embed_dim, embed_dim),
                                             nn.BatchNorm1d(num_region),
                                             nn.Tanh(), nn.Dropout(dropout_rate))
        self.embedding_global = nn.Sequential(nn.Linear(embed_dim, embed_dim),
                                              nn.BatchNorm1d(embed_dim),
                                              nn.Tanh(), nn.Dropout(dropout_rate))
        self.embedding_common = nn.Sequential(nn.Linear(embed_dim, 1))

        self.init_weights()
        self.softmax = nn.Softmax(dim=1)

    def init_weights(self):
        for embeddings in self.children():
            for m in embeddings:
                if isinstance(m, nn.Linear):
                    r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                    m.weight.data.uniform_(-r, r)
                    m.bias.data.fill_(0)
                elif isinstance(m, nn.BatchNorm1d):
                    m.weight.data.fill_(1)
                    m.bias.data.zero_()

    def forward(self, local, raw_global):
        l_emb = self.embedding_local(local)
        g_emb = self.embedding_global(raw_global)

        g_emb = g_emb.unsqueeze(1).repeat(1, l_emb.size(1), 1)
        common = l_emb.mul(g_emb)
        weights = self.embedding_common(common).squeeze(2)
        weights = self.softmax(weights)

        new_global = weights.unsqueeze(2) * local
        new_global = new_global.sum(dim=1)

        new_global = l2norm(new_global, dim=-1)

        return new_global


class SCAN_attention(nn.Module):
    """
    query: (n_context, queryL, d)
    context: (n_context, sourceL, d)
    """

    def __init__(self, embed_size):
        super(SCAN_attention, self).__init__()
        self.fcq = nn.Linear(embed_size, embed_size)
        self.fck = nn.Linear(embed_size, embed_size)
        self.fcv = nn.Linear(embed_size, embed_size)

    def forward(self, query, context, smooth, eps=1e-8):
        sim_k = self.fck(context)
        sim_q = self.fcq(query)
        sim_v = context
        attn = torch.bmm(sim_k, sim_q.permute(0, 2, 1))

        attn = nn.LeakyReLU(0.1)(attn)
        attn = l2norm(attn, 2)

        # --> (batch, queryL, sourceL)
        attn = F.softmax(attn.permute(0, 2, 1) * smooth, dim=2)

        # --> (batch, queryL, d)
        weightedContext = torch.bmm(attn, sim_v)
        weightedContext = l2norm(weightedContext, dim=-1)

        return weightedContext


def func_attention(query, context, smooth, focal_type=None, eps=1e-8, global_emb=None):
    batch_size, queryL, sourceL = context.size(
        0), query.size(1), context.size(1)

    queryT = torch.transpose(query, 1, 2)

    attn = torch.bmm(context, queryT)
    attn = nn.LeakyReLU(0.1)(attn)
    attn = l2norm(attn, 2)

    attn = torch.transpose(attn, 1, 2).contiguous()

    attn = F.softmax(attn * smooth, dim=2)

    if focal_type == 'equal':
        funcH = focal_equal(attn, batch_size, queryL, sourceL)
    elif focal_type == 'prob':
        funcH = focal_prob(attn, batch_size, queryL, sourceL)

    elif focal_type == 'glo':
        re_attn = focal_glo(attn, query, context, global_emb)
    else:
        raise ValueError("unknown focal attention type:", focal_type)

    if focal_type == 'equal' or focal_type == 'prob':
        tmp_attn = funcH * attn
        attn_sum = torch.sum(tmp_attn, dim=-1, keepdim=True)
        re_attn = tmp_attn / attn_sum

    contextT = torch.transpose(context, 1, 2)
    re_attnT = torch.transpose(re_attn, 1, 2).contiguous()
    weightedContext = torch.bmm(contextT, re_attnT)
    weightedContext = torch.transpose(weightedContext, 1, 2)

    weightedContext = l2norm(weightedContext, dim=-1)

    return weightedContext


def focal_glo(attn, query, source, glo):
    query2glo = torch.bmm(query, glo.unsqueeze(-1))
    query2glo = F.softmax(query2glo * 9.0, dim=2)

    source2glo = torch.bmm(source, glo.unsqueeze(-1))
    source2glo = F.softmax(source2glo * 9.0, dim=2)

    source2gloT = source2glo.transpose(1, 2).contiguous()
    funcF = torch.bmm(query2glo, source2gloT)

    funcF = attn * funcF
    return funcF


def focal_equal(attn, batch_size, queryL, sourceL):
    """
    consider the confidence g(x) for each fragment as equal
    sigma_{j} (xi - xj) = sigma_{j} xi - sigma_{j} xj
    attn: (batch, queryL, sourceL)
    """
    funcF = attn * sourceL - torch.sum(attn, dim=-1, keepdim=True)

    fattn = torch.where(funcF > 0, torch.ones_like(attn),
                        torch.zeros_like(attn))
    return fattn


def focal_prob(attn, batch_size, queryL, sourceL):
    """
    consider the confidence g(x) for each fragment as the sqrt
    of their similarity probability to the query fragment
    sigma_{j} (xi - xj)gj = sigma_{j} xi*gj - sigma_{j} xj*gj
    attn: (batch, queryL, sourceL)
    """

    # -> (batch, queryL, sourceL, 1)
    xi = attn.unsqueeze(-1).contiguous()
    # -> (batch, queryL, 1, sourceL)
    xj = attn.unsqueeze(2).contiguous()
    # -> (batch, queryL, 1, sourceL)
    xj_confi = torch.sqrt(xj)

    xi = xi.view(batch_size * queryL, sourceL, 1)
    xj = xj.view(batch_size * queryL, 1, sourceL)
    xj_confi = xj_confi.view(batch_size * queryL, 1, sourceL)

    # -> (batch*queryL, sourceL, sourceL)
    term1 = torch.bmm(xi, xj_confi)
    term2 = xj * xj_confi
    funcF = torch.sum(term1 - term2, dim=-1)  # -> (batch*queryL, sourceL)
    funcF = funcF.view(batch_size, queryL, sourceL)

    fattn = torch.where(funcF > 0, torch.ones_like(attn),
                        torch.zeros_like(attn))
    return fattn

class AttentionFiltration(nn.Module):
    """
    Perform the similarity Attention Filtration with a gate-based attention
    Args: - sim_emb: global and local alignments, shape: (batch_size, L+1, 256)
    Returns; - sim_saf: aggregated alignment after attention filtration, shape: (batch_size, 256)
    """

    def __init__(self, sim_dim):
        super(AttentionFiltration, self).__init__()

        self.attn_sim_w = nn.Linear(sim_dim, 1)
        self.bn = nn.BatchNorm1d(1)

        self.init_weights()

    def forward(self, sim_emb):
        sim_attn = l1norm(torch.sigmoid(self.bn(self.attn_sim_w(sim_emb).permute(0, 2, 1))), dim=-1)
        sim_saf = torch.matmul(sim_attn, sim_emb)
        sim_saf = l2norm(sim_saf.squeeze(1), dim=-1)
        return sim_saf

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

def get_Dependposition(depend, lens):
    temlen = max(lens)
    adj = np.zeros((len(lens), temlen, temlen))
    for j in range(len(depend)):
        dep = depend[j]

        for i, pair in enumerate(dep):
            #if i == 0 or pair[0] >= temlen or pair[1] >= temlen:
            #print(pair)
            if pair[1] == 0 or pair[0] >= temlen or pair[1] >= temlen:
                continue
            adj[j, pair[0], pair[1]] = 1
            adj[j, pair[1], pair[0]] = 1
        adj[j] = adj[j] + np.eye(temlen)
    return torch.from_numpy(adj).cuda().float()


class sims_claculator(nn.Module):
    def __init__(self, opt):
        super(sims_claculator, self).__init__()
        sim_dim = 256
        sgr_step = 3
        #module_name = opt.module_name
        module_name = "SAF"
        self.module_name = module_name

        self.opt = opt
        embed_size = opt.embed_size
        self.v_global_w = VisualSA(embed_size, 0.4,72)
        self.t_global_w = TextSA(embed_size, 0.4)

        self.sim_tranloc_w = nn.Linear(embed_size, sim_dim)
        self.sim_tranglo_w = nn.Linear(embed_size, sim_dim)
        self.sim_trancon_w = nn.Linear(embed_size, sim_dim)
        self.sim_eval_w = nn.Linear(sim_dim, 1)
        self.sigmoid = nn.Sigmoid()


        # self.sigmoid = nn.Sigmoid()
        self.focal_type = 'glo'

        self.scan_attention = SCAN_attention(embed_size)
        self.fck = nn.Linear(embed_size, embed_size)
        self.fcq = nn.Linear(embed_size, embed_size)
        self.fcv = nn.Linear(embed_size, embed_size)

        self.cap_rnn = nn.GRU(embed_size, embed_size, 1, batch_first=True)
        self.img_rnn = nn.GRU(embed_size, embed_size, 1, batch_first=True)


        if module_name == 'SGR':
            self.SGR_module = nn.ModuleList([GraphReasoning(sim_dim) for i in range(sgr_step)])
        elif module_name == 'SAF':
            self.SAF_module = AttentionFiltration(sim_dim)
        else:
            raise ValueError('Invalid input of opt.module_name in opts.py')

        self.init_weights()

    def init_weights(self):
        for m in self.children():
            if isinstance(m, nn.Linear):
                r = np.sqrt(6.) / np.sqrt(m.in_features + m.out_features)
                m.weight.data.uniform_(-r, r)
                m.bias.data.fill_(0)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, img_emb, cap_emb, cap_lens, Iou, Distance, depend):
        sim_all = []
        n_image = img_emb.size(0)
        n_caption = cap_emb.size(0)
        img_relaemb = self.scan_attention(img_emb, img_emb, smooth=9.0)

        weight = Iou.cuda().float()
        distance_weight = Distance.cuda().float()

        weight_sim = weight - distance_weight
        weight_sim = torch.clamp(weight_sim, min=0, max=1)
        weight_sim.cuda().float()
        mask = weight_sim > self.opt.thres

        img_embq = self.fcq(img_emb)
        img_embk = self.fck(img_emb)
        relation = get_relation(img_embq, img_embk)

        img_positionweight = mask.mul(relation)
        img_positionweight = nn.LeakyReLU(0.1)(img_positionweight)
        img_positionweight = l2norm(img_positionweight, 2)
        img_positionweight = F.softmax(img_positionweight.permute(0, 2, 1) * 9.0, dim=2)

        img_positionemb = torch.bmm(img_positionweight, img_emb)
        img_positionemb = l2norm(img_positionemb, dim=-1)

        img_con = (img_relaemb + img_positionemb) / 2
        img_con = l2norm(img_con, dim=-1)

        new_img_emb = l2norm(nn.LeakyReLU(0.1)(img_emb.mul(img_con)), dim=-1)

        img_emb_1 = torch.cat([img_emb, new_img_emb], 1)

        img_emb_2, _ = self.img_rnn(img_emb_1)
        img_emb_3 = torch.cat([img_emb, img_emb], 1)
        img_emb = l2norm(img_emb_2 + img_emb_3, dim=-1)

        img_ave = torch.mean(img_emb, 1)
        img_glo = self.v_global_w(img_emb, img_ave)

        adj_mtx = get_Dependposition(depend, cap_lens)

        for i in range(n_caption):
            # get the i-th sentence
            n_word = cap_lens[i]

            cap_i = cap_emb[i, :n_word, :].unsqueeze(0)
            adj_mtx_i = adj_mtx[i, :n_word, :n_word]

            cap_i_embq = self.fcq(cap_i)
            cap_i_embk = self.fck(cap_i)
            relation_t = get_relation(cap_i_embq, cap_i_embk)

            cap_dependweight = adj_mtx_i.mul(relation_t)
            cap_dependweight = nn.LeakyReLU(0.1)(cap_dependweight)
            cap_dependweight = l2norm(cap_dependweight, 2)
            cap_dependweight = F.softmax(cap_dependweight.permute(0, 2, 1) * 9.0, dim=2)

            cap_dependemb = torch.bmm(cap_dependweight, cap_i)
            cap_dependemb = l2norm(cap_dependemb, dim=-1)

            cap_relaemb = self.scan_attention(cap_i, cap_i, smooth=9.0)

            cap_con = (cap_relaemb + cap_dependemb) / 2
            cap_con = l2norm(cap_con, dim=-1)

            cap_con_expand = cap_con.repeat(n_image, 1, 1)

            new_cap_i_expand = self.scan_attention(cap_con_expand, img_con, smooth=9.0)
            new_cap_i = new_cap_i_expand[0:1, :, :]

            new_cap_i = torch.cat([cap_i, new_cap_i], 1)

            cap_i_2 = torch.cat([cap_i, cap_i], 1)
            cap_i, _ = self.cap_rnn(new_cap_i)
            cap_i = l2norm(cap_i_2 + cap_i, dim=-1)

            cap_i_expand = cap_i.repeat(n_image, 1, 1)

            cap_ave_i = torch.mean(cap_i, 1)
            cap_glo_i = self.t_global_w(cap_i, cap_ave_i)

            Context_img = func_attention(cap_i_expand, img_emb, smooth=9.0, focal_type=self.focal_type,
                                         global_emb=img_glo)

            sim_loc = torch.pow(torch.sub(Context_img, cap_i_expand), 2)
            sim_loc = l2norm(self.sim_tranloc_w(sim_loc), dim=-1)

            sim_glo = torch.pow(torch.sub(img_glo, cap_glo_i), 2)

            sim_glo = l2norm(self.sim_tranglo_w(sim_glo), dim=-1)

            sim_emb = torch.cat([sim_glo.unsqueeze(1), sim_loc], 1)

            if self.module_name == 'SGR':
                for module in self.SGR_module:
                    sim_emb = module(sim_emb)
                sim_vec = sim_emb[:, 0, :]
            else:
                sim_vec = self.SAF_module(sim_emb)

            sim_i = self.sigmoid(self.sim_eval_w(sim_vec))

            sim_all.append(sim_i)

        sim_all = torch.cat(sim_all, 1)
        max_indices = sim_all.argmax(dim=1, keepdim=True)
        Iou = Iou.cuda()
        Distance = Distance.cuda()
        selected_iou = Iou[max_indices.squeeze(), :, :]
        selected_Distance = Distance[max_indices.squeeze(), :, :]
        weight_sim = selected_iou - selected_Distance
        mask_pos = weight_sim > 0

        weight_sim = mask_pos.mul(weight_sim)
        mask_iou = torch.zeros_like(Distance, dtype=torch.bool)
        for i in range(Distance.size(0)):
            for j in range(Distance.size(1)):
                row = Distance[i, j]
                _, min_idx = torch.min(row, dim=0)
                filtered_row = torch.cat([row[:min_idx], row[min_idx + 1:]])
                valid_elements = filtered_row[filtered_row < 1]
                median_value = torch.median(valid_elements).item()  # 
                count_smaller_than_median = (valid_elements < median_value).sum().item()  #
                count_smaller_than_median = max(min(count_smaller_than_median, 9), 3)
                _, idx = torch.topk(filtered_row, k=count_smaller_than_median, largest=False)
                # _, idx = torch.topk(filtered_row, k=5, largest=False)
                mask_iou[i, j, idx] = True
        flattened_top_values = weight_sim[mask_iou]
        total_mean = flattened_top_values.mean()
        total_std = flattened_top_values.std()

        thres_new = 2 * total_std + total_mean

        self.opt.thres = self.opt.thres * 0.7 + thres_new * 0.3

        return sim_all


class Sims_Measuring(nn.Module):
    def __init__(self, opt):
        super(Sims_Measuring, self).__init__()
        self.calculator_1 = sims_claculator(opt)

    def forward(self, img_embs, cap_embs, lengths, Iou, Distance, depend):
        sims = self.calculator_1(img_embs, cap_embs, lengths, Iou, Distance, depend)

        return sims


class Sim_vec(nn.Module):

    def __init__(self, embed_size, opt):
        super(Sim_vec, self).__init__()
        self.sims = Sims_Measuring(opt)

    def forward(self, img_emb, cap_emb, cap_lens, Iou, Distance, depend, is_Train):
        sims = self.sims(img_emb, cap_emb, cap_lens, Iou, Distance, depend)
        return sims, sims


class VSEModel(object):

    def __init__(self, opt):
        # Build Models
        self.grad_clip = opt.grad_clip
        self.img_enc = get_image_encoder(opt.data_name, opt.img_dim, opt.embed_size,
                                         precomp_enc_type=opt.precomp_enc_type,
                                         backbone_source=opt.backbone_source,
                                         backbone_path=opt.backbone_path,
                                         no_imgnorm=opt.no_imgnorm)
        self.txt_enc = get_text_encoder(opt.embed_size, no_txtnorm=opt.no_txtnorm)

        self.sim_vec = Sim_vec(opt.embed_size, opt)

        if torch.cuda.is_available():
            self.img_enc.cuda()
            self.txt_enc.cuda()
            self.sim_vec.cuda()
            cudnn.benchmark = True

        # Loss and Optimizer
        self.criterion = ContrastiveLoss(opt=opt,
                                         margin=opt.margin,
                                         max_violation=opt.max_violation)

        params = list(self.txt_enc.parameters())
        params += list(self.img_enc.parameters())
        params += list(self.sim_vec.parameters())

        self.params = params
        self.opt = opt

        # Set up the lr for different parts of the VSE model
        decay_factor = 1e-4
        if opt.precomp_enc_type == 'basic':
            if self.opt.optim == 'adam':
                all_text_params = list(self.txt_enc.parameters())
                bert_params = list(self.txt_enc.bert.parameters())
                bert_params_ptr = [p.data_ptr() for p in bert_params]
                text_params_no_bert = list()
                for p in all_text_params:
                    if p.data_ptr() not in bert_params_ptr:
                        text_params_no_bert.append(p)
                self.optimizer = torch.optim.AdamW([
                    {'params': text_params_no_bert, 'lr': opt.learning_rate},
                    {'params': bert_params, 'lr': opt.learning_rate * 0.1},
                    {'params': self.img_enc.parameters(), 'lr': opt.learning_rate},
                    {'params': self.sim_vec.parameters(), 'lr': opt.learning_rate},
                ],
                    lr=opt.learning_rate, weight_decay=decay_factor)
            elif self.opt.optim == 'sgd':
                self.optimizer = torch.optim.SGD(self.params, lr=opt.learning_rate, momentum=0.9)
            else:
                raise ValueError('Invalid optim option {}'.format(self.opt.optim))
        else:
            if self.opt.optim == 'adam':
                all_text_params = list(self.txt_enc.parameters())
                bert_params = list(self.txt_enc.bert.parameters())
                bert_params_ptr = [p.data_ptr() for p in bert_params]
                text_params_no_bert = list()
                for p in all_text_params:
                    if p.data_ptr() not in bert_params_ptr:
                        text_params_no_bert.append(p)
                self.optimizer = torch.optim.AdamW([
                    {'params': text_params_no_bert, 'lr': opt.learning_rate},
                    {'params': bert_params, 'lr': opt.learning_rate * 0.1},
                    {'params': self.img_enc.backbone.top.parameters(),
                     'lr': opt.learning_rate * opt.backbone_lr_factor, },
                    {'params': self.img_enc.backbone.base.parameters(),
                     'lr': opt.learning_rate * opt.backbone_lr_factor, },
                    {'params': self.img_enc.image_encoder.parameters(), 'lr': opt.learning_rate},
                ], lr=opt.learning_rate, weight_decay=decay_factor)
            elif self.opt.optim == 'sgd':
                self.optimizer = torch.optim.SGD([
                    {'params': self.txt_enc.parameters(), 'lr': opt.learning_rate},
                    {'params': self.img_enc.backbone.parameters(), 'lr': opt.learning_rate * opt.backbone_lr_factor,
                     'weight_decay': decay_factor},
                    {'params': self.img_enc.image_encoder.parameters(), 'lr': opt.learning_rate},
                ], lr=opt.learning_rate, momentum=0.9, nesterov=True)
            else:
                raise ValueError('Invalid optim option {}'.format(self.opt.optim))

        logger.info('Use {} as the optimizer, with init lr {}'.format(self.opt.optim, opt.learning_rate))

        self.Eiters = 0
        self.data_parallel = False

    def set_max_violation(self, max_violation):
        if max_violation:
            self.criterion.max_violation_on()
        else:
            self.criterion.max_violation_off()

    def state_dict(self):
        state_dict = [self.img_enc.state_dict(), self.txt_enc.state_dict(),
                      self.sim_vec.state_dict()]
        return state_dict

    def load_state_dict(self, state_dict):
        self.img_enc.load_state_dict(state_dict[0], strict=False)
        self.txt_enc.load_state_dict(state_dict[1], strict=False)
        self.sim_vec.load_state_dict(state_dict[2], strict=False)

    def train_start(self):
        """switch to train mode
        """
        self.img_enc.train()
        self.txt_enc.train()
        self.sim_vec.train()

    def val_start(self):
        """switch to evaluate mode
        """
        self.img_enc.eval()
        self.txt_enc.eval()
        self.sim_vec.eval()

    def freeze_backbone(self):
        if 'backbone' in self.opt.precomp_enc_type:
            if isinstance(self.img_enc, nn.DataParallel):
                self.img_enc.module.freeze_backbone()
            else:
                self.img_enc.freeze_backbone()

    def unfreeze_backbone(self, fixed_blocks):
        if 'backbone' in self.opt.precomp_enc_type:
            if isinstance(self.img_enc, nn.DataParallel):
                self.img_enc.module.unfreeze_backbone(fixed_blocks)
            else:
                self.img_enc.unfreeze_backbone(fixed_blocks)

    def make_data_parallel(self):
        self.img_enc = nn.DataParallel(self.img_enc)
        self.txt_enc = nn.DataParallel(self.txt_enc)
        self.sim_vec = nn.DataParallel(self.sim_vec)
        self.data_parallel = True
        logger.info('Image encoder is data paralleled now.')

    @property
    def is_data_parallel(self):
        return self.data_parallel

    def forward_emb(self, images, captions, lengths, image_lengths=None):
        """Compute the image and caption embeddings
        """
        # Set mini-batch dataset
        if self.opt.precomp_enc_type == 'basic':
            if torch.cuda.is_available():
                images = images.cuda()
                captions = captions.cuda()
                image_lengths = image_lengths.cuda()
            img_emb = self.img_enc(images, image_lengths)
        else:
            if torch.cuda.is_available():
                images = images.cuda()
                captions = captions.cuda()
            img_emb = self.img_enc(images)

        # lengths = torch.Tensor(lengths).cuda()
        cap_emb = self.txt_enc(captions, lengths)
        return img_emb, cap_emb, lengths

    def forward_sim(self, img_emb, cap_emb, cap_lens, Iou, Distance, depend):
        is_Train = True
        sim_all, L1 = self.sim_vec(img_emb, cap_emb, cap_lens, Iou, Distance, depend, is_Train)

        return sim_all, L1

    def forward_sim_test(self, img_emb, cap_emb, cap_lens, Iou, Distance, depend):
        is_Train = False
        sim_all, L1 = self.sim_vec(img_emb, cap_emb, cap_lens, Iou, Distance, depend, is_Train)

        return sim_all, L1

    def forward_loss(self, sims):
        """Compute the loss given pairs of image and caption embeddings
        """
        loss = self.criterion(sims)
        self.logger.update('Le', loss.data.item(), sims.size(0))
        return loss

    def train_emb(self, images, captions, lengths, Iou, Distance, depend, image_lengths=None, warmup_alpha=None):
        """One training step given images and captions.
        """
        self.Eiters += 1
        self.logger.update('Eit', self.Eiters)
        self.logger.update('lr', self.optimizer.param_groups[0]['lr'])

        # compute the embeddings
        img_emb, cap_emb, cap_lens = self.forward_emb(images, captions, lengths, image_lengths=image_lengths)
        sims, L1 = self.forward_sim(img_emb, cap_emb, cap_lens, Iou, Distance, depend)

        # measure accuracy and record loss
        self.optimizer.zero_grad()
        loss = self.forward_loss(sims)

        if warmup_alpha is not None:
            loss = loss * warmup_alpha

        message = "%f\n" % (loss)
        log_file2 = os.path.join(self.opt.logger_name, "loss.txt")
        logging_func(log_file2, message)

        # compute gradient and update
        loss.backward()
        if self.grad_clip > 0:
            clip_grad_norm_(self.params, self.grad_clip)
        self.optimizer.step()
