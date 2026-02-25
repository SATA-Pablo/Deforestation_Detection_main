import sys

sys.path.append(
    r"C:\Users\sacha\Desktop\Programmes Perso\TP 2IA\Deforestation_Detection_main"
)

from dino.vision_transformer import vit_small, DINOHead
from data.DeforestationDataset import DeforestationDataset
from dino.DataAugmentation import DataAugmentationDINO, DinoDataset
from torch.utils.data import DataLoader
from torch.utils.data import random_split
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset
import torchvision.transforms as T

from data.DeforestationDataset import normalize  # ou copier normalize ici

class SSLImageOnlyDataset(Dataset):
    """
    Dataset SSL: retourne uniquement des patches d'images (t1+t2 concat => 14 canaux).
    Aucune dépendance aux REFERENCES.
    """

    def __init__(self, imaget1_path, imaget2_path, patch_size=256, overlap_porcent=0.5, transforms=None):
        self.patch_size = patch_size
        self.overlap_porcent = overlap_porcent

        # 1) load images (npy (C,H,W) -> (H,W,C))
        t1 = np.load(imaget1_path).astype(np.float32)
        t2 = np.load(imaget2_path).astype(np.float32)

        # Correction : Remplacer les valeurs NaN ou Inf par 0.0 avant normalisation
        t1 = np.nan_to_num(t1, nan=0.0, posinf=1.0, neginf=0.0)
        t2 = np.nan_to_num(t2, nan=0.0, posinf=1.0, neginf=0.0)

        t1 = np.transpose(t1, (1, 2, 0))
        t2 = np.transpose(t2, (1, 2, 0))

        # 2) normalize like your pipeline
        # Ajout d'une sécurité : clipping léger pour éviter les outliers extrêmes
        t1 = np.clip(t1, -1e6, 1e6)
        t2 = np.clip(t2, -1e6, 1e6)
        t1, t2, _ = normalize(t1, t2)
        
        # Double vérification après normalisation
        t1 = np.nan_to_num(t1)
        t2 = np.nan_to_num(t2)

        # 3) concat channels => (H,W,14)
        self.images = np.concatenate((t1, t2), axis=2)

        self.img_rows, self.img_cols, self.num_channels = self.images.shape

        # 4) compute patch coordinates (same logic as your Corner_Coordinates_Definition)
        self.coordinates, self.pad_tuple_images = self._build_coordinates()

        # 5) pad images (symmetric) like your code
        self.images_padded = np.pad(self.images, self.pad_tuple_images, mode="symmetric")

        # 6) transforms
        # IMPORTANT: your original code applies T.ToTensor() to a HWC numpy array.
        # We'll keep similar behavior.
        self.transforms = transforms or T.Compose([
            T.ToTensor(),
            T.RandomApply([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
            ], p=0.8)
        ])

    def _build_coordinates(self):
        overlap = round(self.patch_size * self.overlap_porcent)
        overlap -= overlap % 2
        stride = self.patch_size - overlap

        step_row = (stride - self.img_rows % stride) % stride
        step_col = (stride - self.img_cols % stride) % stride

        k1 = (self.img_rows + step_row) // stride
        k2 = (self.img_cols + step_col) // stride

        pad_tuple_images = (
            (overlap // 2, overlap // 2 + step_row),
            (overlap // 2, overlap // 2 + step_col),
            (0, 0),
        )

        coords = np.zeros((k1 * k2, 4), dtype=np.int32)
        c = 0
        for i in range(k1):
            for j in range(k2):
                coords[c, 0] = i * stride
                coords[c, 1] = j * stride
                coords[c, 2] = i * stride + self.patch_size
                coords[c, 3] = j * stride + self.patch_size
                c += 1

        return coords, pad_tuple_images

    def __len__(self):
        return self.coordinates.shape[0]

    def __getitem__(self, idx):
        y1, x1, y2, x2 = self.coordinates[idx]
        patch = self.images_padded[y1:y2, x1:x2, :]  # (P,P,C)

        patch = self.transforms(patch)  # tensor (C,P,P)

        return {"images": patch.to(torch.float32)}


# -----------------------------
# Collate for multi-crop
# -----------------------------
def dino_collate(batch):
    n_crops = len(batch[0])
    return [torch.stack([b[k] for b in batch], dim=0) for k in range(n_crops)]

# -----------------------------
# Student/Teacher wrapper
# -----------------------------
class DinoNet(nn.Module):
    def __init__(self, backbone: nn.Module, out_dim: int = 65536):
        super().__init__()
        self.backbone = backbone
        self.head = DINOHead(in_dim=backbone.embed_dim, out_dim=out_dim)

    def forward(self, x):
        # ViT forward returns CLS token embedding (B, embed_dim)
        cls = self.backbone(x)
        return self.head(cls)

# -----------------------------
# DINO Loss (minimal)
# -----------------------------
class DINOLoss(nn.Module):
    def __init__(
        self,
        out_dim: int,
        ncrops: int,
        warmup_teacher_temp: float = 0.04,
        teacher_temp: float = 0.04,
        warmup_teacher_temp_epochs: int = 0,
        nepochs: int = 100,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.ncrops = ncrops
        self.register_buffer("center", torch.zeros(1, out_dim))

        if warmup_teacher_temp_epochs > 0:
            self.teacher_temp_schedule = torch.cat(
                [
                    torch.linspace(warmup_teacher_temp, teacher_temp, warmup_teacher_temp_epochs),
                    torch.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp,
                ]
            )
        else:
            self.teacher_temp_schedule = torch.ones(nepochs) * teacher_temp

    @torch.no_grad()
    def update_center(self, teacher_output):
        batch_center = torch.mean(teacher_output, dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)

    def forward(self, student_output, teacher_output, epoch: int):
        # student_output: list of (B, out_dim), len = ncrops
        # teacher_output: list of (B, out_dim), len = 2 (global crops only)
        student_out = [s / self.student_temp for s in student_output]

        temp = float(self.teacher_temp_schedule[epoch].item())
        teacher_out = [(t - self.center) / temp for t in teacher_output]
        teacher_out = [F.softmax(t, dim=-1).detach() for t in teacher_out]

        total_loss = 0.0
        n_terms = 0

        # teacher on global views i=0,1; student on all views v
        for i in range(len(teacher_out)):
            for v in range(len(student_out)):
                if v == i:
                    continue
                loss = torch.sum(-teacher_out[i] * F.log_softmax(student_out[v], dim=-1), dim=-1).mean()
                total_loss += loss
                n_terms += 1

        total_loss /= max(1, n_terms)
        self.update_center(torch.cat(teacher_output, dim=0))
        return total_loss

# -----------------------------
# EMA update
# -----------------------------
@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, m: float):
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.data.mul_(m).add_(ps.data, alpha=1 - m)

# -----------------------------
# Args
# -----------------------------
class Args:
    phase = "train"
    domains = ["MA"]     # RO/PA/MA
    data_path = "data"
    input_patch_size = 256
    overlap_porcent = 0.5
    task = "deforestation"

# -----------------------------
# Main training
# -----------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Build base dataset -> returns dict with "images" shaped (14,256,256) in your case
    base_ssl = SSLImageOnlyDataset(
    imaget1_path=r"data\AMAZON\IMAGES\18_07_2016_image_R232_67_RO.npy",
    imaget2_path=r"data\AMAZON\IMAGES\21_07_2017_image_R232_67_RO.npy",
    patch_size=256,
    overlap_porcent=0.5)

    print(f"Taille dataset:{len(base_ssl)}")

    # 2) Multi-crop dataset for DINO
    transform = DataAugmentationDINO()   # must return list of crops (2 global + n local)
    dino_ds = DinoDataset(base_ssl, transform)

    loader = DataLoader(
        dino_ds,
        batch_size=8,
        shuffle=True,
        num_workers=0,          # Windows-safe
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=dino_collate,
    )

    # Petit test de batch
    batch_test = next(iter(loader))
    print("Nb vues (crops):", len(batch_test))
    for i, v in enumerate(batch_test):
        print(f"view[{i}] shape:", v.shape, v.dtype)
        if torch.isnan(v).any():
            print(f"ATTENTION: NaN détecté dans l'entrée vue {i}")

    # 3) Student/Teacher networks
    backbone = vit_small(patch_size=16, in_chans=14).to(device)
    student = DinoNet(backbone, out_dim=65536).to(device)
    teacher = DinoNet(vit_small(patch_size=16, in_chans=14).to(device), out_dim=65536).to(device)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False

    # 4) Optimizer
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4, weight_decay=0.04)

    epochs = 200 

    # 5) Loss
    ncrops = len(batch_test)
    criterion = DINOLoss(out_dim=65536, ncrops=ncrops, nepochs=epochs).to(device)

    # 6) Train loop (minimal)
    ema_m = 0.996
    save_dir = Path("checkpoints_dino")
    save_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    for epoch in range(epochs):
        student.train()
        running = 0.0

        for views in loader:
            # views: list of tensors (B, C, H, W), len=ncrops
            views = [v.to(device, non_blocking=True) for v in views]

            # student on all crops
            student_out = [student(v) for v in views]

            # teacher on first 2 (global crops)
            with torch.no_grad():
                teacher_out = [teacher(views[0]), teacher(views[1])]

            loss = criterion(student_out, teacher_out, epoch)

            # Vérification de sécurité pour la perte
            if torch.isnan(loss):
                print(f"Loss NaN détectée à l'étape {global_step}. Skipping batch.")
                optimizer.zero_grad()
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0) # Clip plus serré
            optimizer.step()

            # EMA teacher update
            ema_update(teacher, student, m=ema_m)

            running += float(loss.item())
            global_step += 1

        avg_loss = running / max(1, len(loader))
        print(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f}")

        # save backbone
        torch.save(student.backbone.state_dict(), save_dir / f"vit_small_in14_epoch{epoch+1}.pth")

    print("Done. Saved encoder weights in:", str(save_dir))

if __name__ == "__main__":
    main()