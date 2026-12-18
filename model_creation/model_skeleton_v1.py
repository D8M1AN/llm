import torch
import torch.nn as nn
import numpy as np
import pandas as pd


class Model(nn.Module):

    def __init__(self,
                 hidden_size: int = 0,
                 embedding: int = 0,
                 n_layers: int = 1,
                 dropout: int = 0,
                 params: dict = None):

        '''
        Pass individual paramaters or as a dict (params)
        '''

        # Raise ValueError if all individual params or params dict are not specified

        if bool(hidden_size) & bool(embedding) & bool(n_layers) & bool(dropout) or bool(params):
            raise ValueError('Provide params dict or individual params not both.')

        if bool(params):
            hidden_size, embedding, n_layers, dropout = params.values()

        super(Model, self).__init__()
        self.hidden_size = hidden_size
        self.embedding = embedding
        self.n_layers = n_layers
        self.dropout = dropout
        self.params = params

        self.gru = nn.GRU(
            hidden_size=hidden_size, embedding=embedding, n_layers=n_layers,
            dropout= (0 if n_layers == 1 else dropout), bidirectional=True
        )

    def init_model(self, input_seq, input_lens, hidden=None):

        '''
        Initiate model
        '''

        embedded = self.embedding(input_seq)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, input_lens)

        outputs, hidden = self.gru(packed, hidden)
        outputs, _ = nn.utils.rnn.pack_padded_sequence(outputs)

        outputs = outputs[:, :, :self.hidden_size] + outputs[:, : ,self.hidden_size:]

        return outputs, hidden
