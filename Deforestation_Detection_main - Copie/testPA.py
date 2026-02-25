import os
import json
import glob
import argparse
from datetime import datetime
from argparse import Namespace

import utils

from data.DeforestationDataset import *
from models.Models import *
from options.testoptions import TestOptions
from options.deforestationoptions import *

def main():
    args = TestOptions().initialize()
    args.device_number = torch.cuda.device_count()

    args.checkpoint_savepath = (
        args.experiment_mainpath
        + args.overall_projectname
        + args.experiment_name
        + "/checkpoints"
    )

    if not os.path.exists(args.checkpoint_savepath):
        print("Checkpoint folder does not exist:", args.checkpoint_savepath)
        sys.exit()

    print("Creating the custom dataset")
    if args.dataset_name == 'deforestation':
        args.domains = "PA"
        dataset = DeforestationDataset(args)

    # 🔵 Choix du run
    training_folder = "model_inference"

    args.sh_pretrained_weights = r"C:\Users\sacha\Desktop\Programmes Perso\TP 2IA\Deforestation_Detection_main\EXPERIMENTS\PROVE\DEFORESTATION_DETECTION_P\checkpoints\model_25_02_2026_19_21_41\segmentation_head.pth"
    args.fe_pretrained_weights = r"C:\Users\sacha\Desktop\Programmes Perso\TP 2IA\Deforestation_Detection_main\EXPERIMENTS\PROVE\DEFORESTATION_DETECTION_P\checkpoints\model_25_02_2026_19_21_41\feature_extractor.pth"

    args.results_savepath = (
        args.experiment_mainpath
        + args.overall_projectname
        + args.experiment_name
        + "/results/"
        + training_folder
        + "/"
    )

    os.makedirs(args.results_savepath, exist_ok=True)

    model = Models(args, dataset)
    model.evaluate()

if __name__ == "__main__":
    main()