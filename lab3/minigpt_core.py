"""Mini-GPT: явні Q/K/V, causal attention та незалежна оцінка validation."""
from pathlib import Path
from copy import deepcopy
import time
import math
import random
import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2)

class AttentionHead(nn.Module):
    def __init__(self, embed_dim, head_dim, context_len, dropout):
        super().__init__()
        self.query = nn.Linear(embed_dim, head_dim, bias=False)
        self.key = nn.Linear(embed_dim, head_dim, bias=False)
        self.value = nn.Linear(embed_dim, head_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('causal_mask', torch.tril(torch.ones(context_len, context_len)).bool())
    def forward(self, x):
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(k.shape[-1])
        scores = scores.masked_fill(~self.causal_mask[:x.shape[1], :x.shape[1]], float('-inf'))
        return self.dropout(F.softmax(scores, dim=-1)) @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, n_heads, context_len, dropout):
        super().__init__()
        assert embed_dim % n_heads == 0
        self.heads = nn.ModuleList([AttentionHead(embed_dim, embed_dim // n_heads, context_len, dropout) for _ in range(n_heads)])
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.dropout(self.proj(torch.cat([head(x) for head in self.heads], dim=-1)))

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, n_heads, context_len, dropout):
        super().__init__()
        self.attention = MultiHeadAttention(embed_dim, n_heads, context_len, dropout)
        self.feed_forward = nn.Sequential(nn.Linear(embed_dim, 4 * embed_dim), nn.ReLU(),
                                          nn.Linear(4 * embed_dim, embed_dim), nn.Dropout(dropout))
        self.norm1, self.norm2 = nn.LayerNorm(embed_dim), nn.LayerNorm(embed_dim)
    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, n_heads=4, n_layers=2, context_len=64, dropout=.1):
        super().__init__()
        self.context_len = context_len
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(context_len, embed_dim)
        self.blocks = nn.Sequential(*[TransformerBlock(embed_dim, n_heads, context_len, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)
    def forward(self, ids, targets=None):
        x = self.token_embedding(ids) + self.position_embedding(torch.arange(ids.shape[1], device=ids.device))
        logits = self.lm_head(self.final_norm(self.blocks(x)))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)) if targets is not None else None
        return logits, loss
    @torch.no_grad()
    def generate(self, ids, max_new_tokens=60, temperature=.8, top_k=30):
        if temperature <= 0:
            raise ValueError('temperature має бути додатною')
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(ids[:, -self.context_len:])
            logits = logits[:, -1] / temperature
            if top_k:
                threshold = torch.topk(logits, min(top_k, logits.shape[-1])).values[:, -1:]
                logits = logits.masked_fill(logits < threshold, float('-inf'))
            ids = torch.cat([ids, torch.multinomial(logits.softmax(-1), 1)], dim=1)
        return ids

def get_batch(data, context_len, batch_size, generator):
    starts = torch.randint(len(data) - context_len, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + context_len] for i in starts])
    y = torch.stack([data[i + 1:i + context_len + 1] for i in starts])
    assert torch.equal(x[:, 1:], y[:, :-1]), 'Target мусить бути зміщеним на один токен.'
    for row, start in enumerate(starts):
        assert torch.equal(y[row], data[start + 1:start + context_len + 1])
    return x, y

@torch.no_grad()
def check_causality(model, vocab_size):
    model.eval()
    ids = torch.randint(vocab_size, (2, 16))
    changed = ids.clone(); changed[:, 9:] = torch.randint(vocab_size, changed[:, 9:].shape)
    before, _ = model(ids); after, _ = model(changed)
    torch.testing.assert_close(before[:, :9], after[:, :9], atol=1e-6, rtol=1e-5)

def train_gpt(config, train_data, val_data, root):
    seed_all()
    root = Path(root)
    checkpoint_path = root / 'models' / f"{config['name']}.pt"
    history_path = root / f"{config['name']}_history.csv"
    results_path = root / 'results.csv'
    if checkpoint_path.exists() and history_path.exists() and results_path.exists() and os.environ.get('LAB3_RETRAIN', '0') != '1':
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        saved_results = pd.read_csv(results_path)
        selected = saved_results.loc[saved_results.model == config['name']]
        if checkpoint['train_config'] == config and len(selected) == 1:
            model = MiniGPT(**checkpoint['model_config'])
            model.load_state_dict(checkpoint['state_dict']); model.eval()
            print('Завантажено виконаний прогін:', config['name'], '(LAB3_RETRAIN=1 — повторне навчання)', flush=True)
            return model, pd.read_csv(history_path), selected.iloc[0].dropna().to_dict(), None
    model_keys = ['vocab_size', 'embed_dim', 'n_heads', 'n_layers', 'context_len', 'dropout']
    model_config = {k: config[k] for k in model_keys}
    model = MiniGPT(**model_config)
    check_causality(model, config['vocab_size'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    batch_rng = torch.Generator().manual_seed(42)
    # Оцінювання не змінює стан RNG навчання: частота eval не змінює батчі/dropout.
    eval_rng = torch.Generator().manual_seed(1042)
    fixed_eval = {s: [get_batch(data, config['context_len'], config['batch_size'], eval_rng)
                      for _ in range(config['eval_iters'])]
                  for s, data in [('train', train_data), ('val', val_data)]}
    writer = SummaryWriter(str(root / 'runs' / config['name']))
    records, best_loss, best_state, best_step = [], float('inf'), None, 0
    eval_seconds = 0.0
    started = time.perf_counter()
    for step in range(1, config['max_iters'] + 1):
        model.train()
        x, y = get_batch(train_data, config['context_len'], config['batch_size'], batch_rng)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % config['eval_interval'] == 0 or step == config['max_iters']:
            start_eval = time.perf_counter()
            model.eval()
            with torch.no_grad():
                scores = {s: float(np.mean([model(x, y)[1].item() for x, y in batches]))
                          for s, batches in fixed_eval.items()}
            eval_seconds += time.perf_counter() - start_eval
            records.append({'step': step, 'train_loss': scores['train'], 'val_loss': scores['val']})
            for split, value in scores.items():writer.add_scalar(f'Loss/{split}', value, step)
            if scores['val'] < best_loss:
                best_loss, best_step, best_state = scores['val'], step, deepcopy(model.state_dict())
            if step == 1:
                first_state = deepcopy(model.state_dict())
            print(config['name'], step, {k: round(v, 4) for k, v in scores.items()}, flush=True)
    writer.close()
    root.joinpath('models').mkdir(exist_ok=True)
    checkpoint = {'state_dict': best_state, 'model_config': model_config, 'train_config': config,
                  'best_step': best_step, 'val_loss': best_loss, 'seed': 42}
    torch.save(checkpoint, root / 'models' / f"{config['name']}.pt")
    model.load_state_dict(best_state);model.eval()
    history = pd.DataFrame(records)
    history.to_csv(root / f"{config['name']}_history.csv", index=False)
    result = {'kind': 'mini-GPT', 'model': config['name'], 'val_loss': best_loss,
              'best_step': best_step, 'last_val_loss': records[-1]['val_loss'],
              'parameters': sum(p.numel() for p in model.parameters()),
              'seconds': time.perf_counter() - started, 'eval_seconds': eval_seconds,
              'eval_calls': len(records)}
    return model, history, result, first_state
