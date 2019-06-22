# -*- coding: utf-8 -*-

import json
import pickle

import numpy as np
import torch
from torch.utils import data


class LatentMolsDataset(data.Dataset):
    def __init__(self, latent_space_mols):
        self.data = latent_space_mols

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]
