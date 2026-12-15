import importlib
import random
import cv2
import numpy as np
import os

from dataset import get_dataset

class Config(object):
    """Configuration file."""

    def __init__(self, optname='opt'):
        self.seed = 10
        self.optname = optname
        self.logging = True
        self.debug = False

        model_name = "hovernet"
        model_mode = "fast" # choose either `original` or `fast`

        if model_mode not in ["original", "fast"]:
            raise Exception("Must use either `original` or `fast` as model mode")

        nr_type = 6 # number of nuclear types (including background)
        self.type_classification = True

        aug_shape = [540, 540] 
        act_shape = [256, 256] 
        out_shape = [164, 164] 

        if model_mode == "original":
            if act_shape != [270, 270] or out_shape != [80, 80]:
                raise Exception("If using `original` mode, input shape must be [270,270] and output shape must be [80,80]")
        if model_mode == "fast":
            if act_shape != [256, 256] or out_shape != [164, 164]:
                raise Exception("If using `fast` mode, input shape must be [256,256] and output shape must be [164,164]")

        self.dataset_name = "nucseg" 
        self.log_dir = "logs_nucseg/{}/".format(self.optname)

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        nucseg_dir = os.environ.get("NUCSEG_DIR", os.path.join(repo_root, "Dataset", "NucSeg"))
        splits_dir = os.environ.get("NUCSEG_SPLITS_DIR") or os.path.join(nucseg_dir, "splits")
        self.nucseg_dir = nucseg_dir
        self.splits_dir = splits_dir
        self.split_files = {
            "train": os.path.join(splits_dir, "train.txt"),
            "valid": os.path.join(splits_dir, "val.txt"),
        }

        self.train_dir_list = [
            os.path.join(nucseg_dir, "Train", "540x540_164x164")
        ]
        self.valid_dir_list = [
            os.path.join(nucseg_dir, "Val", "540x540_164x164")
        ]
        self.shape_info = {
            "train": {"input_shape": act_shape, "mask_shape": out_shape, },
            "valid": {"input_shape": act_shape, "mask_shape": out_shape, },
        }

        self.dataset = get_dataset(self.dataset_name)

        module = importlib.import_module(
            "models.{}.{}".format(model_name, self.optname)
            )
        self.model_config = module.get_config(nr_type, model_mode)