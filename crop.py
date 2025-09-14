import os
import glob
import numpy as np
import pandas as pd
import torch
import rasterio
import albumentations
from albumentations.pytorch import ToTensorV2

import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint

from terratorch.datamodules import GenericNonGeoSegmentationDataModule
from terratorch.tasks import SemanticSegmentationTask

# ----------------- 1. GPU Check -----------------
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Using device:", torch.cuda.get_device_name(0))

# ----------------- 2. Paths -----------------
dataset_path = './data/archive'  # adjust to your dataset location
OUT_DIR = "./outputs"

# ----------------- 3. DataModule -----------------
datamodule = GenericNonGeoSegmentationDataModule(
    batch_size=4,
    num_workers=2,
    num_classes=6,

    train_data_root=os.path.join(dataset_path,'train/inputs'),
    train_label_data_root=os.path.join(dataset_path,'train/labels'),
    val_data_root=os.path.join(dataset_path,'val/inputs'),
    val_label_data_root=os.path.join(dataset_path,'val/labels'),
    test_data_root=os.path.join(dataset_path,'test/inputs'),
    test_label_data_root=os.path.join(dataset_path,'test/labels'),
    predict_data_root= os.path.join(dataset_path,'test/inputs'),

    train_split=os.path.join(dataset_path,'train.txt'),
    val_split=os.path.join(dataset_path,'val.txt'),
    test_split=os.path.join(dataset_path,'test.txt'),

    img_grep='*input.tif',
    label_grep='*label_c6.tif',

    train_transform=[
        albumentations.D4(),
        ToTensorV2(),
    ],
    val_transform=None,
    test_transform=None,
    means = [43.377114, 38.762922, 37.587551, 39.397895, 42.61577, 54.785745, 63.259959, 59.998601, 13.367036, 69.212995, 48.322503, 69.708629],
    stds = [3.335747, 4.160813, 5.434037, 9.239101, 8.014329, 6.745426, 8.070073, 7.844921, 2.563382, 16.967517, 15.586694, 9.258978],
    no_data_replace=0,
    no_label_replace=-1,
)

datamodule.setup("fit")

# ----------------- 4. Model Setup -----------------
BANDS =[1,2,3,4,5,6,7,8,9,10,11,12]
NUM_FRAMES = 1
CLASS_WEIGHTS = [0.4761, 0.1702, 0.0334, 0.2674, 0.0204, 0.0326]

backbone_args = dict(
    backbone_pretrained=True,
    backbone="prithvi_eo_v2_300_tl",
    backbone_bands=BANDS,
    backbone_num_frames=1,
)

decoder_args = dict(
    decoder="UperNetDecoder",
    decoder_channels=256,
    decoder_scale_modules=True
)

necks = [
    dict(
        name="ReshapeTokensToImage",
        effective_time_dim=NUM_FRAMES,
    )
]

model_args = dict(
    **backbone_args,
    **decoder_args,
    num_classes=6,
    head_dropout=0.1,
    necks=necks,
    rescale=True
)

model = SemanticSegmentationTask(
    model_args=model_args,
    plot_on_val=False,
    class_weights=CLASS_WEIGHTS,
    loss="dice",
    lr=1e-5,
    optimizer="AdamW",
    optimizer_hparams=dict(weight_decay=0.1),
    freeze_backbone=False,
    freeze_decoder=False,
    model_factory="EncoderDecoderFactory",
    ignore_index=-1
)

# ----------------- 5. Logger & Checkpoints -----------------
logger = TensorBoardLogger(
    save_dir=OUT_DIR,
    name="cropid",
)

checkpoint_callback = ModelCheckpoint(
    monitor="val/Multiclass_Jaccard_Index",
    mode="max",
    dirpath=os.path.join(OUT_DIR, "cropid", "checkpoints"),
    filename="best-checkpoint-{epoch:02d}-{val_loss:.2f}",
    save_top_k=1,
)

# ----------------- 6. Trainer -----------------
trainer = pl.Trainer(
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
    devices=1,
    precision="16-mixed",
    max_epochs=1,
    logger=logger,
    callbacks=[checkpoint_callback],
)

# ----------------- 7. Train -----------------
trainer.fit(model, datamodule=datamodule)
