import torch
import pandas as pd
import numpy as np

class WordToVector:

    def __init__(self, sentence):

        self.sentence = sentence

    def split_sentence(sentence):

        words = sentence.split()

        return words

    def vectorize(words):
