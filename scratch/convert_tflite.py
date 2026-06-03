"""
PointToExpose - Focused ONNX → TFLite Conversion Script
=========================================================
Step 1: yolov8n-seg.onnx  → yolov8n-seg.tflite   (file already exists)
Step 2: mobile_sam.pt      → mobile_sam.onnx → mobile_sam.tflite

Uses only: onnx2tf 1.28.8 + tensorflow 2.20 (already installed)
Does NOT require ai-edge-litert.

Run from project root:
    python scratch/convert_tflite.py
"""

import os
import sys
import shutil
import pathlib
import subprocess
import urllib.request

SCRIPT_DIR  = pathlib.Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
ASSETS_DIR  = PROJECT_DIR / "app" / "src" / "main" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────
#  Helper: ONNX → TFLite  (via onnx2tf SavedModel + tf.lite)
# ──────────────────────────────────────────────────────────────
def onnx_to_tflite(onnx_path: pathlib.Path, tflite_dst: pathlib.Path, tmp_dir: pathlib.Path, **kwargs):
    import tensorflow as tf
    import onnx2tf

    print(f"  [onnx2tf] Converting {onnx_path.name} → SavedModel …")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(tmp_dir),
        not_use_onnxsim=False,
        output_signaturedefs=True,
        disable_group_convolution=True,
        verbosity="error",
        **kwargs
    )

    print(f"  [tf.lite] Converting SavedModel → {tflite_dst.name} …")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(tmp_dir))
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,   # fallback for unsupported ops
    ]
    converter.allow_custom_ops = True
    tflite_model = converter.convert()

    tflite_dst.parent.mkdir(parents=True, exist_ok=True)
    tflite_dst.write_bytes(tflite_model)
    print(f"  ✓ {tflite_dst}  ({tflite_dst.stat().st_size/1024/1024:.1f} MB)")


# ──────────────────────────────────────────────────────────────
#  1. yolov8n-seg
# ──────────────────────────────────────────────────────────────
def convert_yolo():
    dst = ASSETS_DIR / "yolov8n-seg.tflite"
    if dst.exists():
        print(f"[YOLO] Already exists: {dst}")
        return

    onnx_path = PROJECT_DIR / "yolov8n-seg.onnx"
    if not onnx_path.exists():
        print("[YOLO] yolov8n-seg.onnx not found — exporting from ultralytics …")
        from ultralytics import YOLO
        m = YOLO("yolov8n-seg.pt")
        m.export(format="onnx", imgsz=640, simplify=True)
        # ultralytics saves next to the .pt file
        onnx_path = pathlib.Path("yolov8n-seg.onnx")

    print(f"[YOLO] ONNX source: {onnx_path} ({onnx_path.stat().st_size/1024/1024:.1f} MB)")
    tmp = SCRIPT_DIR / "yolo_tf"
    onnx_to_tflite(onnx_path, dst, tmp)


# ──────────────────────────────────────────────────────────────
#  2. MobileSAM
# ──────────────────────────────────────────────────────────────
def export_mobilesam_onnx() -> pathlib.Path:
    """Download weights and export the unified SAM wrapper to ONNX."""
    onnx_path = SCRIPT_DIR / "mobile_sam.onnx"
    if onnx_path.exists():
        print(f"[SAM]  ONNX already exists: {onnx_path}")
        return onnx_path

    # Install mobile_sam package if missing
    try:
        import mobile_sam  # noqa
    except ImportError:
        print("[SAM]  Installing mobile-sam package …")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "git+https://github.com/ChaoningZhang/MobileSAM.git",
            "--no-deps", "-q"
        ])

    import torch
    from mobile_sam import sam_model_registry  # noqa
    from mobile_sam.modeling.sam import Sam    # noqa

    # Download weights
    weights = PROJECT_DIR / "mobile_sam.pt"
    if weights.exists() and weights.stat().st_size < 30 * 1024 * 1024:
        print(f"[SAM]  Existing weights file too small ({weights.stat().st_size/1024/1024:.1f} MB), deleting...")
        weights.unlink()

    if not weights.exists():
        url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/mobile_sam.pt"
        print(f"[SAM]  Downloading weights from {url} …")
        urllib.request.urlretrieve(url, weights)
    print(f"[SAM]  Weights: {weights.stat().st_size/1024/1024:.1f} MB")

    sam: Sam = sam_model_registry["vit_t"](checkpoint=str(weights))
    sam.eval()

    class SamUnified(torch.nn.Module):
        """
        Unified SAM wrapper matching MobileSamSegmentor.kt expectations:
          Input 0: image_nhwc  float32 [1, 256, 256, 3]  (0-1 normalised, NHWC)
          Input 1: coords      float32 [1, 1, 2]          (x,y in 256-space)
          Input 2: labels      float32 [1, 1]             (1.0 = foreground)
          Output:  masks       float32 [1, 1, 256, 256]   (logits)
        """
        def __init__(self, sam_model):
            super().__init__()
            self.sam = sam_model

        def forward(self, image_nhwc, coords, labels):
            # NHWC → NCHW, scale 0-1 → 0-255
            img = image_nhwc.permute(0, 3, 1, 2) * 255.0
            # Resize 256→1024 for image encoder
            img_1024 = torch.nn.functional.interpolate(
                img, size=(1024, 1024), mode="bilinear", align_corners=False
            )
            image_embedding = self.sam.image_encoder(img_1024)

            # Scale coords from 256-space to 1024-space
            coords_1024 = coords * (1024.0 / 256.0)

            sparse_emb, dense_emb = self.sam.prompt_encoder(
                points=(coords_1024, labels.long()),
                boxes=None, masks=None,
            )
            low_res_masks, _ = self.sam.mask_decoder(
                image_embeddings=image_embedding,
                image_pe=self.sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
            )
            return low_res_masks  # [1, 1, 256, 256]

    wrapper = SamUnified(sam)
    wrapper.eval()

    dummy_image  = torch.zeros(1, 256, 256, 3)
    dummy_coords = torch.tensor([[[128.0, 128.0]]])
    dummy_labels = torch.ones(1, 1)

    print("[SAM]  Exporting to ONNX …")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_image, dummy_coords, dummy_labels),
            str(onnx_path),
            input_names=["input_image", "point_coords", "point_labels"],
            output_names=["masks"],
            opset_version=17,
            do_constant_folding=True,
        )
    print(f"[SAM]  ONNX saved: {onnx_path} ({onnx_path.stat().st_size/1024/1024:.1f} MB)")

    print("[SAM]  Simplifying ONNX model via onnxsim …")
    import onnxsim
    import onnx
    model_sim, check = onnxsim.simplify(str(onnx_path))
    assert check, "onnxsim check failed"
    onnx.save(model_sim, str(onnx_path))

    print("[SAM]  Fixing ConvTranspose kernel_shape attributes …")
    model = onnx.load(str(onnx_path))
    initializers = {init.name: init for init in model.graph.initializer}
    fixed_count = 0
    for node in model.graph.node:
        if node.op_type == 'ConvTranspose':
            has_kernel_shape = any(attr.name == 'kernel_shape' for attr in node.attribute)
            if not has_kernel_shape:
                weight_name = node.input[1]
                if weight_name in initializers:
                    dims = list(initializers[weight_name].dims)
                    kernel_shape = dims[2:]
                    attr = onnx.helper.make_attribute('kernel_shape', kernel_shape)
                    node.attribute.append(attr)
                    fixed_count += 1
    if fixed_count > 0:
        print(f"[SAM]  Added missing kernel_shape to {fixed_count} ConvTranspose nodes")
        onnx.save(model, str(onnx_path))

    return onnx_path


def convert_mobilesam():
    dst = ASSETS_DIR / "mobile_sam.tflite"
    if dst.exists():
        print(f"[SAM]  Already exists: {dst}")
        return

    onnx_path = export_mobilesam_onnx()
    tmp = SCRIPT_DIR / "sam_tf"
    onnx_to_tflite(
        onnx_path,
        dst,
        tmp,
        keep_nwc_or_nhwc_or_ndhwc_input_names=["input_image"],
        keep_shape_absolutely_input_names=["point_coords"]
    )


# ──────────────────────────────────────────────────────────────
#  3. Validate
# ──────────────────────────────────────────────────────────────
def validate():
    import tensorflow as tf

    print("\n[VALIDATE] Checking generated TFLite models …")
    ok = True
    for name in ["yolov8n-seg.tflite", "mobile_sam.tflite"]:
        path = ASSETS_DIR / name
        if not path.exists():
            print(f"  ✗ MISSING: {path}")
            ok = False
            continue
        try:
            interp = tf.lite.Interpreter(model_path=str(path))
            interp.allocate_tensors()
            ins  = interp.get_input_details()
            outs = interp.get_output_details()
            print(f"  ✓ {name}  ({path.stat().st_size/1024/1024:.1f} MB)")
            for t in ins:
                print(f"      IN  [{t['index']}] {t['name'][:45]:45s} {str(t['dtype'].__name__):10s} {list(t['shape'])}")
            for t in outs:
                print(f"      OUT [{t['index']}] {t['name'][:45]:45s} {str(t['dtype'].__name__):10s} {list(t['shape'])}")
        except Exception as e:
            print(f"  ✗ {name}: {e}")
            ok = False
    return ok


# ──────────────────────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(" PointToExpose – ONNX → TFLite Conversion")
    print("=" * 60)

    try:
        convert_yolo()
    except Exception as e:
        print(f"[YOLO] ERROR: {e}")
        import traceback; traceback.print_exc()

    try:
        convert_mobilesam()
    except Exception as e:
        print(f"[SAM]  ERROR: {e}")
        import traceback; traceback.print_exc()

    ok = validate()
    print("\n" + ("All done! ✓" if ok else "Some models failed. Check errors above."))
