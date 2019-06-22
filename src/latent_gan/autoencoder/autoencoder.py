# -*- coding: utf-8 -*-

import os

DEFAULT_MODEL_VERSION = '9784435'


def load_model(model_version=None):
    if model_version is None:
        model_version = DEFAULT_MODEL_VERSION
    path = os.path.join(os.path.dirname(os.path.realpath(__file__)), model_version)
    return load_model_from_path(path)


def load_model_from_path(path):
    from ddc_pub import ddc_v3 as ddc
    return ddc.DDC(model_name=path)
