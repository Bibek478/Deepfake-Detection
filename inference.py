import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image
import os
import sys

# ── Architecture definitions (must match training exactly) ────────────────────

class ViTWithPatches(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0)
        for param in self.vit.parameters():
            param.requires_grad = False
        for block in self.vit.blocks[-4:]:
            for param in block.parameters():
                param.requires_grad = True
        for param in self.vit.norm.parameters():
            param.requires_grad = True

    def forward(self, x):
        x = self.vit.patch_embed(x)
        cls_token = self.vit.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.vit.pos_embed
        x = self.vit.pos_drop(x)
        mid_patches = None
        for i, block in enumerate(self.vit.blocks):
            x = block(x)
            if i == 7:
                mid_patches = x[:, 1:].detach()
        x = self.vit.norm(x)
        cls = x[:, 0]
        patches = x[:, 1:]
        return cls, patches, mid_patches


class PatchFakeHead(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def forward(self, patches):
        return self.head(patches).squeeze(-1)


class GlobalHead(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.fc = nn.Linear(dim, 3)

    def forward(self, cls_token):
        return self.fc(cls_token)


class SpatialDecoderV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip_proj = nn.Sequential(
            nn.Conv2d(768, 512, kernel_size=1),
            nn.GroupNorm(8, 512),
            nn.GELU()
        )
        self.stage1 = nn.Sequential(
            nn.ConvTranspose2d(768, 512, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 512),
            nn.GELU()
        )
        self.stage2 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 256),
            nn.GELU()
        )
        self.stage3 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU()
        )
        self.stage4 = nn.Sequential(
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def forward(self, patches, mid_patches=None):
        B = patches.shape[0]
        x = patches.permute(0, 2, 1).reshape(B, 768, 14, 14)
        x = self.stage1(x)
        if mid_patches is not None:
            mid = mid_patches.permute(0, 2, 1).reshape(B, 768, 14, 14)
            mid = self.skip_proj(mid)
            mid = F.interpolate(mid, size=(28, 28), mode='bilinear', align_corners=False)
            x = x + mid
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x


class DeepfakeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone  = ViTWithPatches()
        self.patch_head  = PatchFakeHead()
        self.global_head = GlobalHead()
        self.decoder     = SpatialDecoderV2()

    def forward(self, x):
        cls, patches, mid_patches = self.backbone(x)
        patch_scores   = self.patch_head(patches)
        global_score   = self.global_head(cls)
        reconstruction = self.decoder(patches, mid_patches)
        return global_score, patch_scores, reconstruction


# ── Inference transform (no augmentation — deterministic) ────────────────────

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
])

CLASS_NAMES = ['Real', 'Synthetic', 'Tampered']


# ── Core prediction function ──────────────────────────────────────────────────

def predict(model, image_path, device):
    """
    Run inference on a single image.
    Returns: predicted class, confidence scores, patch_scores, reconstructed image
    """
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)   # (1, 3, 224, 224)

    model.eval()
    with torch.no_grad():
        global_score, patch_scores, reconstructed = model(img_tensor)

    probs      = torch.softmax(global_score, dim=1)[0]    # (3,)
    pred_class = torch.argmax(probs).item()

    return {
        'path'         : image_path,
        'prediction'   : CLASS_NAMES[pred_class],
        'confidence'   : probs[pred_class].item() * 100,
        'probs'        : {CLASS_NAMES[i]: probs[i].item() * 100 for i in range(3)},
        'patch_scores' : patch_scores[0],                 # (196,)
        'reconstructed': reconstructed[0],                # (3, 224, 224)
        'img_tensor'   : img_tensor[0],                   # (3, 224, 224)
    }


# ── Visualization ─────────────────────────────────────────────────────────────

def visualize(result, save_path=None):
    img_np = result['img_tensor'].permute(1, 2, 0).cpu().numpy()
    img_np = np.clip(img_np, 0, 1)

    # Patch heatmap (N3)
    patch_probs = torch.sigmoid(result['patch_scores']).cpu().numpy()
    patch_map   = patch_probs.reshape(14, 14)
    patch_map   = cv2.resize(patch_map, (224, 224), interpolation=cv2.INTER_CUBIC)
    patch_map   = (patch_map - patch_map.min()) / (patch_map.max() - patch_map.min() + 1e-8)

    # Reconstruction error map (N2)
    orig_t  = result['img_tensor'].unsqueeze(0)
    recon_t = result['reconstructed'].unsqueeze(0)
    with torch.no_grad():
        orig_patches  = F.unfold(orig_t,  kernel_size=16, stride=16)
        recon_patches = F.unfold(recon_t, kernel_size=16, stride=16)
        patch_err     = ((orig_patches - recon_patches) ** 2).mean(dim=1).squeeze(0)
    recon_map = patch_err.cpu().numpy().reshape(14, 14)
    recon_map = cv2.resize(recon_map, (224, 224), interpolation=cv2.INTER_CUBIC)
    recon_map = (recon_map - recon_map.min()) / (recon_map.max() - recon_map.min() + 1e-8)

    # Reconstructed image
    recon_np = result['reconstructed'].permute(1, 2, 0).cpu().numpy()
    recon_np = np.clip(recon_np, 0, 1)

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    pred  = result['prediction']
    conf  = result['confidence']
    fname = os.path.basename(result['path'])

    fig.suptitle(
        f"{fname}  →  Predicted: {pred}  ({conf:.1f}%)\n"
        f"Real: {result['probs']['Real']:.1f}%  |  "
        f"Synthetic: {result['probs']['Synthetic']:.1f}%  |  "
        f"Tampered: {result['probs']['Tampered']:.1f}%",
        fontsize=13, fontweight='bold'
    )

    axes[0].imshow(img_np)
    axes[0].set_title("Original", fontsize=11)
    axes[0].axis('off')

    axes[1].imshow(recon_np)
    axes[1].set_title("Reconstructed", fontsize=11)
    axes[1].axis('off')

    axes[2].imshow(img_np)
    axes[2].imshow(patch_map, cmap='jet', alpha=0.5)
    axes[2].set_title("Patch Fakeness Map", fontsize=11)
    axes[2].axis('off')

    axes[3].imshow(img_np)
    axes[3].imshow(recon_map, cmap='hot', alpha=0.5)
    axes[3].set_title("Recon Error Map", fontsize=11)
    axes[3].axis('off')

    combined = (patch_map + recon_map) / 2.0
    axes[4].imshow(img_np)
    axes[4].imshow(combined, cmap='jet', alpha=0.55)
    axes[4].set_title("Combined", fontsize=11)
    axes[4].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved → {save_path}")

    plt.show()

def run_class_samples(model, device, n=3):
    CLASS_DIRS = {
        'Real'     : r"D:\FInal\Main\dataset_zip\test\real",
        'Synthetic': r"D:\FInal\Main\dataset_zip\test\synthetic",
        'Tampered' : r"D:\FInal\Main\sid_subset-20251122T124913Z-1-001\sid_subset\tampered",
    }
    MASK_DIR = r"D:\FInal\Main\sid_subset-20251122T124913Z-1-001\sid_subset\masks"

    exts = ('.png', '.jpg', '.jpeg', '.webp')

    for class_name, folder in CLASS_DIRS.items():
        print(f"\n{'='*60}")
        print(f"  Class: {class_name}")
        print(f"{'='*60}")

        all_images = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith(exts)
        ]

        if not all_images:
            print(f"  No images found in {folder}")
            continue

        sampled = random.sample(all_images, min(n, len(all_images)))

        for img_path in sampled:
            fname = os.path.basename(img_path)
            print(f"\n  Processing: {fname}")

            try:
                result = predict(model, img_path, device)

                correct = (result['prediction'].lower() == class_name.lower())
                status  = "✓ CORRECT" if correct else "✗ WRONG"

                print(f"  True Label : {class_name}")
                print(f"  Prediction : {result['prediction']}  {status}")
                print(f"  Confidence : {result['confidence']:.1f}%")
                print(f"  Real       : {result['probs']['Real']:.1f}%")
                print(f"  Synthetic  : {result['probs']['Synthetic']:.1f}%")
                print(f"  Tampered   : {result['probs']['Tampered']:.1f}%")

                # ── Try to find matching mask ─────────────────────────────
                mask_np = None
                if class_name == 'Tampered':
                    # Robust mask search: try several naming patterns, then fallback
                    stem = os.path.splitext(fname)[0]
                    mask_path = None

                    # common candidate patterns
                    candidates = []
                    for ext in exts:
                        candidates.append(os.path.join(MASK_DIR, fname))
                        candidates.append(os.path.join(MASK_DIR, stem + ext))
                        candidates.append(os.path.join(MASK_DIR, stem + "_mask" + ext))
                        candidates.append(os.path.join(MASK_DIR, stem + "-mask" + ext))
                        candidates.append(os.path.join(MASK_DIR, stem + "_masked" + ext))

                    for c in candidates:
                        if os.path.exists(c):
                            mask_path = c
                            break

                    # fallback: case-insensitive substring match inside MASK_DIR
                    if mask_path is None and os.path.isdir(MASK_DIR):
                        lower_stem = stem.lower()
                        for mf in os.listdir(MASK_DIR):
                            if lower_stem in mf.lower():
                                candidate = os.path.join(MASK_DIR, mf)
                                if os.path.isfile(candidate):
                                    mask_path = candidate
                                    break

                    if mask_path:
                        mask_img = Image.open(mask_path).convert('L').resize((224, 224))
                        mask_np  = np.array(mask_img).astype(np.float32) / 255.0
                        print(f"  Mask found : {os.path.basename(mask_path)}")
                    else:
                        print(f"  Mask       : not found for {fname}")
                        # helpful debug output for diagnosing why masks are missing
                        print(f"  Tried candidates (examples): {candidates[:6]}")
                        if os.path.isdir(MASK_DIR):
                            sample_list = os.listdir(MASK_DIR)[:10]
                            print(f"  First files in MASK_DIR ({MASK_DIR}): {sample_list}")

                # ── Visualization ─────────────────────────────────────────
                img_np = result['img_tensor'].permute(1, 2, 0).cpu().numpy()
                img_np = np.clip(img_np, 0, 1)

                # Patch heatmap (N3)
                patch_probs = torch.sigmoid(result['patch_scores']).cpu().numpy()
                patch_map   = patch_probs.reshape(14, 14)
                patch_map   = cv2.resize(patch_map, (224, 224), interpolation=cv2.INTER_CUBIC)
                patch_map   = (patch_map - patch_map.min()) / (patch_map.max() - patch_map.min() + 1e-8)

                # Reconstruction error map (N2)
                orig_t  = result['img_tensor'].unsqueeze(0)
                recon_t = result['reconstructed'].unsqueeze(0)
                with torch.no_grad():
                    orig_patches  = F.unfold(orig_t,  kernel_size=16, stride=16)
                    recon_patches = F.unfold(recon_t, kernel_size=16, stride=16)
                    patch_err     = ((orig_patches - recon_patches) ** 2).mean(dim=1).squeeze(0)
                recon_map = patch_err.cpu().numpy().reshape(14, 14)
                recon_map = cv2.resize(recon_map, (224, 224), interpolation=cv2.INTER_CUBIC)
                recon_map = (recon_map - recon_map.min()) / (recon_map.max() - recon_map.min() + 1e-8)

                combined = (patch_map + recon_map) / 2.0

                # ── Figure: 6 cols if mask exists, 5 cols otherwise ───────
                n_cols = 6 if mask_np is not None else 5
                fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))

                title_color = 'green' if correct else 'red'
                fig.suptitle(
                    f"{fname}\n"
                    f"True: {class_name}  |  Pred: {result['prediction']}  {status}  "
                    f"({result['confidence']:.1f}%)\n"
                    f"Real: {result['probs']['Real']:.1f}%  |  "
                    f"Synthetic: {result['probs']['Synthetic']:.1f}%  |  "
                    f"Tampered: {result['probs']['Tampered']:.1f}%",
                    fontsize=12, fontweight='bold', color=title_color
                )

                axes[0].imshow(img_np)
                axes[0].set_title("Original", fontsize=11)
                axes[0].axis('off')

                recon_np = result['reconstructed'].permute(1, 2, 0).cpu().numpy()
                recon_np = np.clip(recon_np, 0, 1)
                axes[1].imshow(recon_np)
                axes[1].set_title("Reconstructed", fontsize=11)
                axes[1].axis('off')

                axes[2].imshow(img_np)
                axes[2].imshow(patch_map, cmap='jet', alpha=0.5)
                axes[2].set_title("Patch Fakeness", fontsize=11)
                axes[2].axis('off')

                axes[3].imshow(img_np)
                axes[3].imshow(recon_map, cmap='hot', alpha=0.5)
                axes[3].set_title("Recon Error", fontsize=11)
                axes[3].axis('off')

                axes[4].imshow(img_np)
                axes[4].imshow(combined, cmap='jet', alpha=0.55)
                axes[4].set_title("Combined", fontsize=11)
                axes[4].axis('off')

                # Col 6 — Ground truth mask (only for tampered with mask found)
                if mask_np is not None:
                    axes[5].imshow(img_np)
                    axes[5].imshow(mask_np, cmap='Reds', alpha=0.6)
                    axes[5].set_title("Ground Truth Mask", fontsize=11)
                    axes[5].axis('off')

                plt.tight_layout()
                save_path = os.path.splitext(img_path)[0] + "_result.png"
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"  Saved → {save_path}")
                plt.show()

            except Exception as e:
                print(f"  ERROR: {e}")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── CONFIG — change these two lines only ──────────────────────────────────
    MODEL_PATH = r"best_model-N.pth"       # path to your downloaded checkpoint
    IMAGE_DIR  = r"C:\Users\bibek\Downloads\real.jpeg"          # folder with images to test
                                         # OR set to a single image path
    # ──────────────────────────────────────────────────────────────────────────

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model = DeepfakeTransformer().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"Model loaded from {MODEL_PATH}")

    # Collect image paths
    if os.path.isfile(IMAGE_DIR):
        image_paths = [IMAGE_DIR]
    else:
        exts = ('.png', '.jpg', '.jpeg', '.webp')
        image_paths = [
            os.path.join(IMAGE_DIR, f)
            for f in os.listdir(IMAGE_DIR)
            if f.lower().endswith(exts)
        ]
        image_paths.sort()

    if not image_paths:
        print(f"No images found at {IMAGE_DIR}")
        sys.exit(1)

    print(f"Found {len(image_paths)} image(s)\n")

    # Run inference on each image
    for img_path in image_paths:
        print(f"Processing: {img_path}")
        try:
            result = predict(model, img_path, device)
            print(f"  Prediction : {result['prediction']}")
            print(f"  Confidence : {result['confidence']:.1f}%")
            print(f"  Real       : {result['probs']['Real']:.1f}%")
            print(f"  Synthetic  : {result['probs']['Synthetic']:.1f}%")
            print(f"  Tampered   : {result['probs']['Tampered']:.1f}%")

            save_path = os.path.splitext(img_path)[0] + "_result.png"
            visualize(result, save_path=save_path)

        except Exception as e:
            print(f"  ERROR: {e}")

        print()
        # ── Option 2: 3 random images from each class ─────────────────────────
        print("\n\n=== RUNNING CLASS SAMPLES ===")
        run_class_samples(model, device, n=3)


if __name__ == "__main__":
    main()