import torch
import pandas as pd
import numpy as np
import spacy

class TextToTrainData:

    def __init__(self, text, model_version, word_len=17):

        self.text = text
        self.model_version = model_version
        self.word_len = word_len


    def load_model(model_version):

        model = spacy.load(model_version)

        return model

    def text_to_doc(text, model):

        doc = model(text)

        return doc

    def next_word_target(doc, word_len):

        sentences = pd.DataFrame()
        targets = pd.DataFrame()

        for i in len(doc):

            sentence = list(doc)[i:i + word_len]
            target = list(doc)[i + word_len + 1]

            sentence
