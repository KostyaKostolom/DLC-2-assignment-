"""Offline detectors: CSV in, same rows plus score and alert out. Never accesses URLs."""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class CharCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, 5, padding=2)
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(128, 1)
    def forward(self, x, lengths=None):
        x = torch.relu(self.conv(self.embedding(x).transpose(1, 2)))
        if lengths is not None:
            mask = torch.arange(x.shape[-1], device=x.device)[None, :] >= lengths.to(x.device)[:, None]
            x = x.masked_fill(mask[:, None, :], -torch.inf)
        return self.head(self.dropout(x.amax(dim=-1))).squeeze(-1)

class LogGRU(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 16, padding_idx=0)
        self.gru = nn.GRU(16, 64, batch_first=True)
        self.head = nn.Linear(64, 1)
    def forward(self, x, lengths):
        p = pack_padded_sequence(self.embedding(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(p)
        return self.head(h[-1]).squeeze(-1)

def parse_events(value):
    # Accept CSV fields such as "E5 E22 E5" or "[E5,E22,E5]".
    text = str(value).strip().strip('[]')
    return tuple(t.strip("\"'") for t in re.split(r'[,\s]+', text) if t.strip("\"'"))

def encode(sequences, vocab, L):
    x = np.zeros((len(sequences), L), dtype=np.int32)
    lengths = np.ones(len(sequences), dtype=np.int64)
    for i, seq in enumerate(sequences):
        ids = [vocab.get(t, 1) for t in seq[:L]] or [1]
        x[i, :len(ids)] = ids
        lengths[i] = len(ids)
    return x, lengths

def score_model(model, x, lengths, device='cpu', batch_size=256):
    model.eval(); predictions = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            xb = torch.as_tensor(x[start:start+batch_size], dtype=torch.long, device=device)
            lb = torch.as_tensor(lengths[start:start+batch_size], dtype=torch.long)
            predictions.append(model(xb, lb).sigmoid().cpu().numpy())
    return np.concatenate(predictions) if predictions else np.empty(0)

def score_dataframe(frame, model_dir):
    model_dir = Path(model_dir)
    if ('url' in frame) == ('events' in frame):
        raise ValueError('Input must contain exactly one of url or events.')
    url = 'url' in frame
    field = 'url' if url else 'events'
    if frame[field].isna().any(): raise ValueError(f'Missing values in {field}')
    checkpoint = torch.load(model_dir / ('char_cnn.pt' if url else 'log_gru.pt'), map_location='cpu', weights_only=True)
    vocab, L = checkpoint['vocab'], checkpoint['length']
    model = (CharCNN if url else LogGRU)(len(vocab)+2)
    model.load_state_dict(checkpoint['state_dict'])
    seq = frame[field].astype(str).tolist() if url else [parse_events(v) for v in frame[field]]
    x, lengths = encode(seq, vocab, L)
    scores = score_model(model, x, lengths)
    result = frame.copy()
    result['score'] = scores
    result['alert'] = (scores >= checkpoint['threshold']).astype(int)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_csv'); parser.add_argument('output_csv')
    parser.add_argument('--models', default=str(Path(__file__).resolve().parent/'models'))
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output = score_dataframe(pd.read_csv(args.input_csv), args.models)
    output.to_csv(args.output_csv, index=False)
    print(f'Scored {len(output)} rows; alerts: {output.alert.sum()}')
    print(output.head().to_string(index=False))

if __name__ == '__main__': main()
