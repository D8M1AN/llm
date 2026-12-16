import torch
import pandas as pd
import numpy as np
import spacy

class TextToTrainData:

    def __init__(self, text):

        self.text = text


    def next_word_target(text):

        for i in range(len(text)):
