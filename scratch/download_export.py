"""
PointToExpose - Model Export Script
=====================================
Exports:
  1. yolov8n-seg.tflite  via ultralytics YOLO API
  2. mobile_sam.tflite   via PyTorch -> ONNX -> TFLite

Run from the project root:
    python scratch/download_export.py
"""

import os
import sys
import shutil
import pathlib
import subprocess

SCRIPT_DIR  = pathlib.Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
ASSETS_DIR  = PROJECT_DIR / "app" / "src" / "main" / "assets"

ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
#  1. YOLOv8n-seg → TFLite
# ──────────────────────────────────────────────
def export_yolo():
    yolo_dst = ASSETS_DIR / "yolov8n-seg.tflite"
    if yolo_dst.exists():
        print(f"[YOLO] Already exists: {yolo_dst}")
        return

    print("[YOLO] Loading yolov8n-seg.pt and exporting to TFLite …")
    from ultralytics import YOLO
    model = YOLO("yolov8n-seg.pt")
    # export returns path to the export directory / tflite file
    out = model.export(format="tflite", imgsz=640, half=False)
    print(f"[YOLO] Exported to: {out}")

    # Locate the .tflite file - ultralytics saves it as
    # yolov8n-seg_saved_model/yolov8n-seg_full_integer_quant.tflite  OR
    # yolov8n-seg_saved_model/yolov8n-seg_float32.tflite  etc.
    out_path = pathlib.Path(str(out))
    if out_path.suffix == ".tflite":
        tflite_src = out_path
    else:
        # search inside the saved_model dir
        candidates = list(pathlib.Path(".").glob("**/*.tflite"))
        if not candidates:
            raise FileNotFoundError("No .tflite file found after export")
        # prefer the float32 variant (largest = most info)
        candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
        tflite_src = candidates[0]

    shutil.copy2(tflite_src, yolo_dst)
    print(f"[YOLO] ✓ Copied to {yolo_dst}  ({yolo_dst.stat().st_size/1024/1024:.1f} MB)")


# ──────────────────────────────────────────────
#  2. MobileSAM → ONNX → TFLite
# ──────────────────────────────────────────────
def export_mobile_sam():
    sam_dst = ASSETS_DIR / "mobile_sam.tflite"
    if sam_dst.exists():
        print(f"[SAM]  Already exists: {sam_dst}")
        return

    # ---------- 2a. Install mobile_sam if missing ----------
    try:
        import mobile_sam  # noqa
    except ImportError:
        print("[SAM]  Installing mobile-sam …")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "git+https://github.com/ChaoningZhang/MobileSAM.git",
            "--no-deps"
        ])
        import mobile_sam  # noqa

    # ---------- 2b. Install onnx / onnx2tf if missing ----------
    for pkg, import_name in [("onnx", "onnx"), ("onnx2tf", "onnx2tf")]:
        try:
            __import__(import_name)
        except ImportError:
            print(f"[SAM]  Installing {pkg} …")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "--no-deps"])

    import torch
    import numpy as np
    import onnx
    import tensorflow as tf

    from mobile_sam import sam_model_registry, SamPredictor  # noqa
    from mobile_sam.modeling.sam import Sam  # noqa

    # ---------- 2c. Download weights ----------
    WEIGHTS = pathlib.Path("mobile_sam.pt")
    if not WEIGHTS.exists():
        print("[SAM]  Downloading mobile_sam.pt …")
        import urllib.request
        url = (
            "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
        )
        urllib.request.urlretrieve(url, WEIGHTS)
    print(f"[SAM]  Weights: {WEIGHTS} ({WEIGHTS.stat().st_size/1024/1024:.1f} MB)")

    # ---------- 2d. Build model ----------
    sam: Sam = sam_model_registry["vit_t"](checkpoint=str(WEIGHTS))
    sam.eval()

    # ---------- 2e. Create a unified wrapper ----------
    # The Android MobileSamSegmentor.kt expects:
    #   Input 0: image      float32 [1, 256, 256, 3]   (NHWC, 0-1 normalised)
    #   Input 1: coords     float32 [1, 1, 2]           (x, y in 256-space)
    #   Input 2: labels     float32 [1, 1]              (1.0 = foreground)
    #   Output 0: masks     float32 [1, 1, 256, 256]   (logits before sigmoid)

    class SamUnifiedWrapper(torch.nn.Module):
        """Single-model wrapper that calls encoder then decoder."""

        def __init__(self, sam_model: Sam):
            super().__init__()
            self.sam = sam_model
            # The image encoder of MobileSAM expects 1024×1024 RGB in [0,255].
            # We resize internally.

        def forward(
            self,
            image_nhwc: torch.Tensor,   # [1, 256, 256, 3]  float32 0-1
            coords: torch.Tensor,        # [1, 1, 2]          float32
            labels: torch.Tensor,        # [1, 1]             float32
        ) -> torch.Tensor:               # [1, 1, 256, 256]

            # Convert NHWC → NCHW and scale to [0, 255]
            img = image_nhwc.permute(0, 3, 1, 2) * 255.0   # [1,3,256,256]

            # Resize to 1024×1024 for the encoder
            img_1024 = torch.nn.functional.interpolate(
                img, size=(1024, 1024), mode="bilinear", align_corners=False
            )                                                 # [1,3,1024,1024]

            # Encode
            image_embedding = self.sam.image_encoder(img_1024)  # [1,256,64,64]

            # Prepare prompts: coords are in 256-space → scale to 1024-space
            coords_1024 = coords * (1024.0 / 256.0)            # [1,1,2]

            # Sparse / dense embeddings from the prompt encoder
            sparse_emb, dense_emb = self.sam.prompt_encoder(
                points=(coords_1024, labels.long()),
                boxes=None,
                masks=None,
            )

            # Decode
            low_res_masks, _ = self.sam.mask_decoder(
                image_embeddings=image_embedding,
                image_pe=self.sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
            )  # [1, 1, 256, 256]

            return low_res_masks

    wrapper = SamUnifiedWrapper(sam)
    wrapper.eval()

    # ---------- 2f. Export to ONNX ----------
    ONNX_PATH = SCRIPT_DIR / "mobile_sam.onnx"
    dummy_image  = torch.zeros(1, 256, 256, 3)
    dummy_coords = torch.tensor([[[128.0, 128.0]]])
    dummy_labels = torch.ones(1, 1)

    print("[SAM]  Exporting to ONNX …")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_image, dummy_coords, dummy_labels),
            str(ONNX_PATH),
            input_names=["input_image", "point_coords", "point_labels"],
            output_names=["masks"],
            opset_version=17,
            do_constant_folding=True,
            dynamic_axes=None,  # fixed shapes for mobile
        )
    print(f"[SAM]  ONNX saved: {ONNX_PATH}")

    # ---------- 2g. ONNX → TFLite via onnx2tf ----------
    try:
        import onnx2tf  # noqa
        print("[SAM]  Converting ONNX → TFLite via onnx2tf …")
        onnx2tf.convert(
            input_onnx_file_path=str(ONNX_PATH),
            output_folder_path=str(SCRIPT_DIR / "mobile_sam_tf"),
            not_use_onnxsim=False,
            output_signaturedefs=False,
            disable_group_convolution=True,
            verbosity="error",
        )

        # onnx2tf writes a SavedModel; now convert to TFLite flat file
        saved_model_dir = SCRIPT_DIR / "mobile_sam_tf"
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        tflite_model = converter.convert()

    except Exception as e:
        print(f"[SAM]  onnx2tf failed ({e}), falling back to onnx-tf …")
        # Fallback: onnx-tf
        subprocess.check_call([sys.executable, "-m", "pip", "install", "onnx-tf", "--no-deps"])
        import onnx
        from onnx_tf.backend import prepare  # noqa

        onnx_model = onnx.load(str(ONNX_PATH))
        tf_rep = prepare(onnx_model)
        saved_model_dir = SCRIPT_DIR / "mobile_sam_onnxtf"
        tf_rep.export_graph(str(saved_model_dir))

        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        tflite_model = converter.convert()

    # ---------- 2h. Write flat .tflite ----------
    tmp_tflite = SCRIPT_DIR / "mobile_sam.tflite"
    with open(tmp_tflite, "wb") as f:
        f.write(tflite_model)

    shutil.copy2(tmp_tflite, sam_dst)
    print(f"[SAM]  ✓ Copied to {sam_dst}  ({sam_dst.stat().st_size/1024/1024:.1f} MB)")


# ──────────────────────────────────────────────
#  3. Validate both models
# ──────────────────────────────────────────────
def validate():
    import tensorflow as tf
    import numpy as np

    print("\n[VALIDATE] Checking models …")
    for name in ["yolov8n-seg.tflite", "mobile_sam.tflite"]:
        path = ASSETS_DIR / name
        if not path.exists():
            print(f"  ✗ MISSING: {path}")
            continue
        interp = tf.lite.Interpreter(model_path=str(path))
        interp.allocate_tensors()
        ins  = interp.get_input_details()
        outs = interp.get_output_details()
        print(f"  ✓ {name}  ({path.stat().st_size/1024/1024:.1f} MB)")
        for t in ins:
            print(f"      IN  [{t['index']}] {t['name']:40s} {t['dtype'].__name__:10s} {t['shape']}")
        for t in outs:
            print(f"      OUT [{t['index']}] {t['name']:40s} {t['dtype'].__name__:10s} {t['shape']}")


# ──────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(" PointToExpose – Model Export")
    print("=" * 60)
    export_yolo()
    export_mobile_sam()
    validate()
    print("\nAll done! ✓")
