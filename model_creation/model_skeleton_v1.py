import torch
import torch.nn as nn
import numpy as np
import pandas as pd



class Model(nn.Module):

    def __init__(self, hidden_size, embedding, n_layers=1, dropout=0):

        super(Model, self).__init__()
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.embedding = embedding
        self.n_layers = n_layers
        self.dropout = dropout

        self.gru = nn.GRU(
            hidden_size=hidden_size, embedding=embedding, n_layers=n_layers,
            dropout=(0, if n_layers == 1, else dropout), bidirectional=True
        )

    def init_model(self, input_seq, input_lens, hidden=None):

        embedded = self.embedding(input_seq)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, input_lens)

        outputs, hidden = self.gru(packed, hidden)
        outputs, _ = nn.utils.rnn.pack_padded_sequence(outputs)

        outputs = outputs[:, :, :self.hidden_size] + outputs[:, : ,self.hidden_size:]

        return outputs, hidden
