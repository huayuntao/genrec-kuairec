"""序列级因果 Transformer + 两种检索头：

- gen：分层 SID 解码头。第 l 层的输入 = 用户隐状态 + 层位置向量 + 前 l-1 层所选码的嵌入之和，
  经过共享 MLP 后按层输出 512 类。一次前向给出序列里所有位置的 8 层预测（teacher forcing）。
- dot：点积双塔。物料塔与输入侧共用 ItemEncoder（SID 码嵌入 + 多模态向量），能给没见过的新物料打分。

物料输入侧不使用原子 ID 嵌入（id_emb=False 时），所以新物料天然有表示。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LEVELS, CODES = 8, 512


class ItemEncoder(nn.Module):
    def __init__(self, d: int, use_sid=True, use_emb=True, n_ids: int = 0):
        super().__init__()
        self.use_sid, self.use_emb = use_sid, use_emb
        self.code = nn.Embedding(LEVELS * CODES, d) if use_sid else None
        self.proj = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d)) if use_emb else None
        self.idemb = nn.Embedding(n_ids, d) if n_ids else None
        self.register_buffer("offset", torch.arange(LEVELS) * CODES, persistent=False)

    def forward(self, sid, emb, idx=None):
        x = 0
        if self.code is not None:
            # embedding_bag 直接求和，不生成 [..., 8, d] 的中间张量（几百万物料时省 8 倍显存）
            flat = (sid.long() + self.offset).reshape(-1, LEVELS)
            x = x + F.embedding_bag(flat, self.code.weight, mode="sum").view(*sid.shape[:-1], -1)
        if self.proj is not None:
            x = x + self.proj(emb.float())
        if self.idemb is not None:
            x = x + self.idemb(idx.clamp(min=0))
        return x


class SeqRec(nn.Module):
    def __init__(self, d=256, layers=4, heads=4, max_len=64, head="gen", use_sid=True, use_emb=True,
                 n_ids=0, use_lv=True, dropout=0.1, xattn=False):
        super().__init__()
        self.d, self.head_type, self.max_len, self.xattn = d, head, max_len, xattn
        self.item = ItemEncoder(d, use_sid, use_emb, n_ids)
        self.lv = nn.Embedding(2, d) if use_lv else None
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        if head == "gen":
            self.prefix = nn.Embedding(LEVELS * CODES, d)
            self.level = nn.Embedding(LEVELS, d)
            self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.out_ln = nn.LayerNorm(d)
            self.out_w = nn.Parameter(torch.randn(LEVELS, CODES, d) * d ** -0.5)
            self.out_b = nn.Parameter(torch.zeros(LEVELS, CODES))
            self.register_buffer("offset", torch.arange(LEVELS) * CODES, persistent=False)
            if xattn:
                # 解码头对历史序列做交叉注意力（第 t 个位置只看前 t 个物料）
                self.x_ln = nn.LayerNorm(d)
                self.x_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        else:
            self.user_proj = nn.Linear(d, d)
            self.item_proj = nn.Linear(d, d)

    # ---------- 序列编码 ----------
    def encode(self, sid, emb, lv, idx, length_mask):
        """sid [B,L,8]、emb [B,L,64]、lv [B,L]、idx [B,L]；length_mask [B,L] 为 True 的位置是真实物料。"""
        B, L = length_mask.shape
        x = self.item(sid, emb, idx)
        if self.lv is not None:
            x = x + self.lv(lv.long())
        x = x + self.pos(torch.arange(L, device=x.device))
        x = x * length_mask.unsqueeze(-1)
        causal = torch.triu(torch.full((L, L), float("-inf"), device=x.device), diagonal=1)
        h = self.tf(self.drop(x), mask=causal, is_causal=True)
        return self.ln(h)

    # ---------- 分层 SID 头 ----------
    def level_logits(self, h, prefix_sum, level: int, mem=None, mem_mask=None):
        """h [N,(B,)d]，prefix_sum 同形（前 level 层所选码嵌入之和）-> [..., 512]。
        mem [N,Lh,d] / mem_mask [N,Lh]（True 为填充）：xattn 时解码头注意的历史序列。"""
        z = h + self.level.weight[level] + prefix_sum
        if self.xattn:
            z = z + self._xattn(z, mem, mem_mask)
        z = z + self.mlp(z)
        return F.linear(self.out_ln(z), self.out_w[level], self.out_b[level])

    def _xattn(self, z, mem, mem_mask):
        squeeze = z.dim() == 2
        q = self.x_ln(z.unsqueeze(1) if squeeze else z)
        out, _ = self.x_attn(q, mem, mem, key_padding_mask=mem_mask, need_weights=False)
        return out.squeeze(1) if squeeze else out

    def gen_loss(self, h, tgt_sid, mask):
        """h [B,L,d]；tgt_sid [B,L,8]（位置 j 的目标是下一个物料）；mask [B,L]。返回逐层平均交叉熵。"""
        if self.xattn:
            return self._gen_loss_xattn(h, tgt_sid, mask)
        hs = h[mask]                      # [P, d]
        ts = tgt_sid[mask].long()         # [P, 8]
        pe = self.prefix(ts + self.offset)  # [P, 8, d]
        prefix = torch.cumsum(pe, dim=1) - pe   # 第 l 层只看前 l-1 层
        z = hs.unsqueeze(1) + self.level.weight.unsqueeze(0) + prefix
        z = z + self.mlp(z)
        logits = torch.einsum("pld,lcd->plc", self.out_ln(z), self.out_w) + self.out_b
        loss = F.cross_entropy(logits.reshape(-1, CODES), ts.reshape(-1), reduction="none").view(-1, LEVELS)
        return loss.mean(0)               # [8] 各层损失

    def _gen_loss_xattn(self, h, tgt_sid, mask):
        """所有位置一起算：查询 (t, l) 只能注意位置 <= t 的历史。"""
        B, L, d = h.shape
        ts = tgt_sid.long().clamp(min=0)
        pe = self.prefix(ts + self.offset)                      # [B,L,8,d]
        prefix = torch.cumsum(pe, dim=2) - pe
        z = h.unsqueeze(2) + self.level.weight.view(1, 1, LEVELS, d) + prefix
        z = z.reshape(B, L * LEVELS, d)
        pos = torch.arange(L, device=h.device)
        attn_mask = pos.repeat_interleave(LEVELS).unsqueeze(1) < pos.unsqueeze(0)   # [L*8, L]，True 为不可见
        q = self.x_ln(z)
        out, _ = self.x_attn(q, h, h, attn_mask=attn_mask, need_weights=False)
        z = (z + out).view(B, L, LEVELS, d)[mask]                # [P,8,d]
        z = z + self.mlp(z)
        logits = torch.einsum("pld,lcd->plc", self.out_ln(z), self.out_w) + self.out_b
        tsm = ts[mask]
        loss = F.cross_entropy(logits.reshape(-1, CODES), tsm.reshape(-1), reduction="none").view(-1, LEVELS)
        return loss.mean(0)

    # ---------- 点积头 ----------
    def user_vec(self, h):
        return F.normalize(self.user_proj(h), dim=-1)

    def item_vec(self, sid, emb, idx=None):
        return F.normalize(self.item_proj(self.item(sid, emb, idx)), dim=-1)
