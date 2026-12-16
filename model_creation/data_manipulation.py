import torch
import pandas as pd
import numpy as np
import spacy

class TextToTrainData:

    def __init__(self, text, model_version):

        self.text = text
        self.model_version = model_version


    def load_model(model_version):

        model = spacy.load(model_version)

        return model

    def text_to_doc(text, model):

        doc = model(text)

        return doc
