# Spatial Lock Tracker (PointToExpose) — Technical Manual & Architecture Reference

Spatial Lock Tracker is an advanced Android application demonstrating real-time, hardware-accelerated **3D spatial target tracking** on mobile devices. A user locks onto any object in their field of view by tapping the screen. The application then projects a 3D lock vector, tracks it dynamically under device rotation using hardware Inertial Measurement Unit (IMU) sensors, and corrects for translation/drift using local visual correlation (template matching) and deep learning segmentors (**YOLOv8-seg** and **MobileSAM**).

This document serves as a comprehensive mathematical and architectural guide for onboarding new developers.

---

## 1. High-Level System Architecture

The application is structured into three distinct layers:
1. **User Interface Layer (Jetpack Compose):** Renders the camera feed (local or Bluetooth-streamed), draws HUD elements, overlays neon segmentation silhouettes, overlays real-time telemetry, and captures screen tap coordinates.
2. **State Lifecycle & Tracking Engine (`ObjectTrackerEngine`):** Coordinates rotation sensor events, updates tracking states, translates coordinate frames, and handles continuous drift correction.
3. **Mathematical & Deep Learning Inference Core (`SpatialMath`, `YoloSegmentor`, `MobileSamSegmentor`, `VisualTemplateTracker`):** Performs low-level matrix and vector operations, and runs hardware-accelerated TFLite segmentor inferences.

```mermaid
graph TD
    UI[MainTrackingScreen - Jetpack Compose] -->|1. Tap / Frame Updates| OTE[ObjectTrackerEngine]
    OTE -->|2. Projection & Orientation Rotation| SM[SpatialMath]
    OTE -->|3. Drift Correction| VTT[VisualTemplateTracker]
    OTE -->|4. Instance Segmentation| YOLO[YoloSegmentor]
    OTE -->|5. Point Prompt Segmentation| SAM[MobileSamSegmentor]
    YOLO -->|GPU Delegate / CPU| TFLite[TensorFlow Lite Interpreter]
    SAM -->|Select TF Ops / CPU| TFLite
    
    subgraph Input Sources
        CamX[Local CameraX Preview] -->|Grayscale / Color Bitmaps| UI
        BTS[Bluetooth RFCOMM SPP Stream] -->|JPEG Frame Decoders| UI
    end
```

---

## 2. Mathematical Modeling & Localization Foundations

To localize and track an arbitrary object in 3D space using a 2D camera feed and rotation sensors, the app models coordinate systems and projection vectors using projective geometry.

### 2.1 Coordinate Spaces

Four coordinate spaces are defined and utilized:
1. **Screen Space (2D):** 
   * Origin $(0, 0)$ is at the top-left of the screen.
   * $+X$ extends horizontally to the right.
   * $+Y$ extends vertically downwards.
   * Coordinates are measured in pixels: $x \in [0, \text{width}]$, $y \in [0, \text{height}]$.
2. **Camera Space (3D):**
   * Origin $(0, 0, 0)$ is centered at the physical camera lens.
   * $+X$ points to the right.
   * $+Y$ points upwards.
   * $-Z$ points straight into the scene (viewing direction).
   * $+Z$ points out of the screen, towards the user's face.
3. **Fixed World Space (3D):**
   * A coordinate frame locked in physical space at the moment the user taps the screen.
   * Stationary relative to rotation.
4. **Device Space (3D):**
   * The local coordinate system of the device, rotating dynamically as the user moves the phone.

```
          Camera Space (3D)                     Screen Space (2D)
              ^+Y                                (0,0)------------> +X
               |                                   |
               |                                   |  o Tap Point (tx, ty)
       -Z <----+-----> +X                          |
              /                                    v +Y
             /
           v+Z (Towards User)
```

---

### 2.2 Unprojecting: 2D Screen Tap $\to$ 3D Camera Ray

When the screen is tapped at coordinate $(t_x, t_y)$, we unproject this point into a 3D unit direction vector $v_{\text{cam\_unit}}$ pointing from the camera lens towards the object in 3D camera space.

1. **Calculate Focal Length in Pixels ($f_y$):**
   The camera's vertical Field of View (FOV) angle $\theta_{\text{FOV}}$ (default is $60^\circ$) is mapped to the screen's half-height $c_y = \frac{\text{height}}{2}$:
   $$\tan\left(\frac{\theta_{\text{FOV}}}{2}\right) = \frac{c_y}{f_y} \implies f_y = \frac{c_y}{\tan\left(\frac{\theta_{\text{FOV}}}{2}\right)}$$
   This dynamic calculation guarantees coordinate alignment regardless of screen resolution, aspect ratio, or display scaling.

2. **Map 2D Coordinates to Normalized Camera Space:**
   We shift the origin to the center of the screen $(c_x, c_y)$ and invert the $Y$ axis (since screen $Y$ points down, but camera $Y$ points up):
   $$x_{\text{norm}} = t_x - c_x$$
   $$y_{\text{norm}} = c_y - t_y$$

3. **Construct the 3D Ray ($v_{\text{cam}}$):**
   Since the camera looks down the negative $Z$ axis:
   $$v_{\text{cam}} = \begin{bmatrix} x_{\text{norm}} \\ y_{\text{norm}} \\ -f_y \end{bmatrix}$$

4. **Normalize to a Unit Vector ($v_{\text{cam\_unit}}$):**
   $$v_{\text{cam\_unit}} = \frac{v_{\text{cam}}}{\|v_{\text{cam}}\|} = \frac{1}{\sqrt{x_{\text{norm}}^2 + y_{\text{norm}}^2 + f_y^2}} \begin{bmatrix} x_{\text{norm}} \\ y_{\text{norm}} \\ -f_y \end{bmatrix}$$

*Implemented in:* [`SpatialMath.unproject()`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/SpatialMath.kt#L96)

---

### 2.3 Quaternion Orientations & World Space Lock

To maintain a spatial lock under rotation, we represent the device's physical orientation using a unit quaternion $q = [q_x, q_y, q_z, q_w] = (\mathbf{q}_{\text{vec}}, q_w)$.

1. **Locking Step:**
   When the user taps the screen, we query the orientation sensor and lock the baseline quaternion as $q_{\text{init}}$. We transform the unit camera ray $v_{\text{cam\_unit}}$ into the fixed relative world frame $v_{\text{world}}$:
   $$v_{\text{world}} = q_{\text{init}} \otimes v_{\text{cam\_unit}} \otimes q_{\text{init}}^{-1}$$

2. **Real-time Tracking Step:**
   On every subsequent frame, as the device rotates, the sensor provides the current quaternion $q_{\text{current}}$. We rotate the fixed world vector $v_{\text{world}}$ back into the current moving device coordinate frame $v_{\text{device}}$:
   $$v_{\text{device}} = q_{\text{current}}^{-1} \otimes v_{\text{world}} \otimes q_{\text{current}}$$
   Because unit quaternions have $q^{-1} = q^*$ (the conjugate), this operation is:
   $$v_{\text{device}} = q_{\text{current}}^* \otimes v_{\text{world}} \otimes q_{\text{current}}$$
   Where $q^* = [-q_x, -q_y, -q_z, q_w]$.

*Implemented in:* [`SpatialMath.rotateVectorByQuaternion()`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/SpatialMath.kt#L43) and [`SpatialMath.rotateVectorByConjugateQuaternion()`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/SpatialMath.kt#L68)

---

### 2.4 Optimized Rodrigues Quaternion Vector Rotation

Performing standard quaternion multiplications requires allocating temporary objects, which induces garbage collector (GC) thrashing and high frame-rate stuttering inside 50Hz sensor loops. We avoid this by using a highly optimized, allocation-free vector rotation formula derived from Rodrigues' rotation formula.

Let a vector $V$ be rotated by a unit quaternion $q = (\mathbf{q}_{\text{vec}}, q_w)$, where $\mathbf{q}_{\text{vec}} = [q_x, q_y, q_z]^T$:
$$V' = q \otimes V \otimes q^{-1}$$
Expanding the quaternion algebra using vector dot ($\cdot$) and cross ($\times$) products yields:
$$V' = (q_w^2 - \|\mathbf{q}_{\text{vec}}\|^2)V + 2(\mathbf{q}_{\text{vec}} \cdot V)\mathbf{q}_{\text{vec}} + 2q_w(\mathbf{q}_{\text{vec}} \times V)$$
Using the vector triple cross product identity:
$$\mathbf{q}_{\text{vec}} \times (\mathbf{q}_{\text{vec}} \times V) = (\mathbf{q}_{\text{vec}} \cdot V)\mathbf{q}_{\text{vec}} - \|\mathbf{q}_{\text{vec}}\|^2 V$$
We substitute this identity back into the expansion:
$$V' = V + 2q_w(\mathbf{q}_{\text{vec}} \times V) + 2\mathbf{q}_{\text{vec}} \times (\mathbf{q}_{\text{vec}} \times V)$$
Factoring out $2\mathbf{q}_{\text{vec}}$:
$$V' = V + 2\mathbf{q}_{\text{vec}} \times (\mathbf{q}_{\text{vec}} \times V + q_w V)$$

This formulation requires only two cross products, eliminating intermediate quaternion constructions. 

**Code translation matching the math:**
```kotlin
// t = 2 * (q_vec x V)
val tx = 2.0f * (qy * vz - qz * vy)
val ty = 2.0f * (qz * vx - qx * vz)
val tz = 2.0f * (qx * vy - qy * vx)

// V' = V + q_w * t + q_vec x t
result[0] = vx + qw * tx + (qy * tz - qz * ty)
result[1] = vy + qw * ty + (qz * tx - qx * tz)
result[2] = vz + qw * tz + (qx * ty - qy * tx)
```

---

### 2.5 Projecting: 3D Camera Space $\to$ 2D Screen Space

To display the tracking crosshair, the device space vector $P_{\text{device}} = (x_d, y_d, z_d)$ is projected back to 2D screen coordinates $(p_x, p_y)$.

1. **Depth Boundary Check:**
   Because the camera points down the negative $Z$ axis, the object is in front of the lens only if $z_d < 0$. If $z_d \ge 0$, the object is behind the phone, and the projection is marked invalid. We define $\text{depth} = -z_d$.
2. **Perspective Division and Center Offset:**
   $$p_x = f_y \cdot \left(\frac{x_d}{\text{depth}}\right) + c_x = f_y \cdot \left(\frac{x_d}{-z_d}\right) + c_x$$
   $$p_y = c_y - f_y \cdot \left(\frac{y_d}{\text{depth}}\right) = c_y - f_y \cdot \left(\frac{y_d}{-z_d}\right)$$
   *Note:* The $p_y$ subtraction is required because screen $Y$ increases downwards, while camera space $Y$ increases upwards.

*Implemented in:* [`SpatialMath.project()`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/SpatialMath.kt#L130)

---

### 2.6 Out-of-Field-of-View (FOV) Chevron Navigation

When the tracked object rotates behind the device or falls outside the screen bounds, the app draws a navigational chevron pointing towards the target's position on the screen's boundary.

```
          +-------------------------------------+
          |              B_H/2                  |  Boundary Inset (padding)
          |        +---------------+            |
          |        |               |            |
          |  B_W/2 |    (cx,cy)----|-----> t*cos(phi)
          |        |        \      |            |
          |        |         \ phi |            |
          |        +----------\----+            |
          |                    v Arrow (x_arrow, y_arrow)
          +-------------------------------------+
```

1. **Calculate the Bearing Angle ($\phi$):**
   Given current camera space coordinates $(x_c, y_c)$:
   $$\phi = \operatorname{atan2}(-y_c, x_c)$$
   We negate $y_c$ to align the angle representation with screen space conventions.
2. **Ray-Box Intersection on Inset Boundaries:**
   Let $B_W = \text{width} - 2 \cdot \text{padding}$ and $B_H = \text{height} - 2 \cdot \text{padding}$ represent the width and height of the boundary box.
   The ray starting at center $(c_x, c_y)$ is defined as $(c_x + t\cos\phi, c_y + t\sin\phi)$. We compute the intersection parameters $t_x$ (with the vertical edges) and $t_y$ (with the horizontal edges):
   $$t_x = \begin{cases} \left| \frac{B_W / 2}{\cos\phi} \right| & \text{if } \cos\phi \neq 0 \\ \infty & \text{otherwise} \end{cases}$$
   $$t_y = \begin{cases} \left| \frac{B_H / 2}{\sin\phi} \right| & \text{if } \sin\phi \neq 0 \\ \infty & \text{otherwise} \end{cases}$$
   The actual intersection occurs at the first boundary crossed:
   $$t = \min(t_x, t_y)$$
3. **Map the Arrow Coordinate:**
   $$x_{\text{arrow}} = c_x + t\cos\phi$$
   $$y_{\text{arrow}} = c_y + t\sin\phi$$
4. **Draw and Rotate Chevron:**
   The canvas translates to $(x_{\text{arrow}}, y_{\text{arrow}})$, rotates by $\phi_{\text{degrees}} + 90^\circ$ (so the pointer tip faces outward), and renders the shape.

*Implemented in:* [`MainTrackingScreen.kt` - `getEdgeIntercept()`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/MainTrackingScreen.kt#L1254)

---

### 2.7 Visual Correction & Re-anchoring Mathematics

Hardware gyroscopes/rotation sensors accumulate error drift over time and are physically incapable of detecting linear translation (moving the phone sideways). To resolve this, the tracker performs visual drift correction at 5-10Hz.

If template matching or object detection determines that the target is visually located at screen coordinates $(x_{\text{visual}}, y_{\text{visual}})$, the system re-anchors the spatial world lock vector $v_{\text{world}}$:

1. **Unproject the Visual Coordinate:**
   Convert $(x_{\text{visual}}, y_{\text{visual}})$ under current camera parameters to get $v_{\text{cam\_visual}}$, representing the true line-of-sight ray in current camera space.
2. **Re-align World Vector:**
   Rotate this ray back into the world frame using the current orientation quaternion $q_{\text{current}}$:
   $$v_{\text{world}} = q_{\text{current}} \otimes v_{\text{cam\_visual}} \otimes q_{\text{current}}^{-1}$$
   This updates the baseline ray, correcting for accumulated IMU drift and linear translation.

*Implemented in:* [`ObjectTrackerEngine.reanchorTarget()`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/ObjectTrackerEngine.kt#L510)

---

## 3. Computer Vision & Grayscale Template Matching (SSD Engine)

For objects not covered by YOLO classes, or as a fast backup during segmentation failures, the tracker uses a pure Kotlin, OpenCV-free **Sum of Squared Differences (SSD)** template matcher.

```
       Grayscale Template (32x32)          Search Window (120x120)
            +-------+                       +-----------------------------+
            |       |                       |                             |
            | 32x32 |                       |       +-------+             |
            |       |                       |       | u,v   |             |
            +-------+                       |       | 32x32 |             |
                                            |       +-------+             |
                                            |                             |
                                            +-----------------------------+
```

1. **Fast Integer Luminance Approximation:**
   RGB pixels are converted to a single grayscale intensity value to speed up comparison operations by 3x. We use a bit-shift integer formula:
   $$Y = \frac{R + 2G + B}{4} = (R + (G \ll 1) + B) \gg 2$$
2. **Sliding Window SSD Search:**
   A template $I_{\text{temp}}$ of size $M \times M$ ($32 \times 32$) is captured on lock. On subsequent frames, it slides within a local search window $I_{\text{search}}$ of size $W \times W$ ($120 \times 120$) centered on the projected tracking point. We search for the coordinates $(u, v)$ that minimize the SSD cost function:
   $$\operatorname{SSD}(u, v) = \sum_{y=0}^{M-1} \sum_{x=0}^{M-1} \left( I_{\text{temp}}(x, y) - I_{\text{search}}(u + x, v + y) \right)^2$$
3. **Pruning Branch Optimization (Early Exit):**
   Since the search executes on the main thread, the loop is highly optimized. If the running sum of squared differences for a candidate index $(u,v)$ exceeds the minimum SSD found so far ($\text{ssd} \ge \text{minSSD}$), the inner summation loop is terminated early, pruning the branch and saving CPU cycles.
4. **Coordinate Update:**
   The new tracking coordinate is mapped back from search space offsets:
   $$x_{\text{match}} = \text{searchLeft} + u_{\text{best}} + \frac{M}{2}$$
   $$y_{\text{match}} = \text{searchTop} + v_{\text{best}} + \frac{M}{2}$$

*Implemented in:* [`VisualTemplateTracker.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/VisualTemplateTracker.kt)

---

## 4. Deep Learning Model Inferences & Mappings

The application utilizes two deep learning models compiled for TensorFlow Lite. Since the standard TFLite compiler translates convolutional layers from PyTorch's NCHW (Batch, Channels, Height, Width) format to NHWC (Batch, Height, Width, Channels) format, the Kotlin engine adapts its array layout mappings accordingly.

### 4.1 YOLOv8 Instance Segmentation Output Decoding

The model [`yolov8n-seg.tflite`](file:///d:/office/PointToExpose/app/src/main/assets/yolov8n-seg.tflite) runs on $640 \times 640 \times 3$ input frames, and generates two outputs:

1. **Output 0 (`[1, 116, 8400]`):** Bounding boxes, class scores, and prototype coefficients for 8400 anchors.
   * `output0[0][0..3][b]`: Coordinates $[c_x, c_y, w, h]$ (center X, center Y, width, height) of bounding box $b$.
   * `output0[0][4..83][b]`: Confidence scores for the 80 COCO classes.
   * `output0[0][84..115][b]`: 32 mask coefficients ($C_i$) associated with bounding box $b$.
2. **Output 1 (`[1, 160, 160, 32]`):** The 32 prototype mask channels ($P$).

#### 4.1.1 Non-Maximum Suppression (NMS)
To discard duplicate overlapping bounding boxes, NMS is performed on candidates exceeding the confidence threshold ($0.35$). The overlap is determined by Intersection over Union (IoU):
$$\operatorname{IoU}(A, B) = \frac{\operatorname{Area}(A \cap B)}{\operatorname{Area}(A \cup B)}$$
If two candidate boxes overlap by $\ge 0.45$, the candidate with the lower score is discarded.

#### 4.1.2 Reconstructing and Cropping the Segmentation Mask
The final high-resolution mask for each box is computed as a linear combination of its coefficients and the prototype masks:
$$\operatorname{logit}(y, x) = \sum_{i=0}^{31} C_i \cdot P(y, x, i)$$
$$\operatorname{mask}(y, x) = \sigma(\operatorname{logit}(y, x)) = \frac{1}{1 + e^{-\operatorname{logit}(y, x)}}$$
Where $\sigma(z)$ is the sigmoid activation function. 

To conserve memory and GPU rendering bandwidth, the $160 \times 160$ mask is cropped to the exact dimensions of the bounding box before being uploaded to Compose:
$$\text{scale} = \frac{160}{\text{modelSize}}$$
$$\operatorname{croppedMask}(y, x) = \operatorname{globalMask}(m_{\text{top}} + y, m_{\text{left}} + x)$$
Where $m_{\text{top}}, m_{\text{left}}$ are the bounding box boundaries mapped to $160 \times 160$ space.

*Implemented in:* [`YoloSegmentor.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/YoloSegmentor.kt)

---

### 4.2 MobileSAM Promptable Segmentation Input Mappings

[`mobile_sam.tflite`](file:///d:/office/PointToExpose/app/src/main/assets/mobile_sam.tflite) isolates specific target silhouettes based on user coordinate tap prompts.

* **Input 0 (`input_image`):** Shape `[1, 256, 3, 256]`. Due to `onnx2tf` conversions, the pixel channel buffer is packed in a specific `Height -> Channels -> Width` sequence:
  ```kotlin
  for (y in 0 until 256) {
      // Red Channel
      for (x in 0 until 256) { ... }
      // Green Channel
      for (x in 0 until 256) { ... }
      // Blue Channel
      for (x in 0 until 256) { ... }
  }
  ```
* **Input 1 (`point_coords`):** Shape `[1, 2, 1]` containing the normalized prompt coordinate $[x, y]$ scaled to $256 \times 256$.
* **Input 2 (`point_labels`):** Shape `[1, 1]` containing `1.0f` (foreground point).
* **Output 0 (`masks`):** Shape `[1, 1, 256, 256]` raw logits.

*Implemented in:* [`MobileSamSegmentor.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/MobileSamSegmentor.kt)

---

### 4.3 Conversion Pipeline & Troubleshooting Missing Attributes

To compile the original PyTorch model (`.pt`) files into TFLite models, we use a conversion script located in the `scratch/` directory.

```bash
# Execute from project root
$env:PYTHONIOENCODING="utf-8"
python scratch/convert_tflite.py
```

The conversion script fixes two major issues:
1. **ConvTranspose Attributes:** PyTorch's ONNX exporter sometimes omits the `kernel_shape` attribute in `ConvTranspose` nodes, causing conversion tools like `onnx2tf` to crash. The script dynamically extracts these dimensions from weight initializers and injects them back into the ONNX graph before exporting.
2. **Flex Operations (GELU/Erf):** MobileSAM's TinyViT encoder utilizes the Error Function (`Erf`), which is unsupported by the default TFLite CPU/GPU runtime. We resolve this by linking the Select TensorFlow Ops delegate in the Android build:
   ```kotlin
   implementation(libs.tensorflow.lite.select.tf.ops)
   ```

---

## 5. Software Architecture & Codebase Deep-Dive

### 5.1 [`MainActivity.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/MainActivity.kt)
The entry point of the Android Application. It enables full-screen edge-to-edge drawing capabilities and embeds the Compose UI container.
* `onCreate(savedInstanceState: Bundle?)`: Instantiates and loads the main composition entry point (`MainTrackingScreen`) wrapped inside the custom UI Theme.

### 5.2 [`MainTrackingScreen.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/MainTrackingScreen.kt)
Houses the user interface structure and canvas operations.
* `MainTrackingScreen()`: Checks and requests runtime Camera and Bluetooth permissions.
* `CameraTrackerLayout(...)`: Sets up the CameraX analyzer, registers the `ObjectTrackerEngine`, manages Bluetooth SPP background sockets, and defines the screen draw loops.
* `Canvas(...)`: Uses a Compose Canvas to draw L-brackets, holographic scanning circles, and neon segmentation masks.
* `LaunchedEffect(engine.isLocked, cameraControl)`: Starts a background coroutine loop that dynamically triggers CameraX Auto-Focus (AF) and Auto-Exposure (AE) centered at the tracked target's bounding box coordinates every 350ms to ensure steady image details.

### 5.3 [`ObjectTrackerEngine.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/ObjectTrackerEngine.kt)
The state machine managing spatial locations, rotation events, and visual corrections.
* `startTracking() / stopTracking()`: Binds and unbinds listeners for `Sensor.TYPE_GAME_ROTATION_VECTOR` at 50Hz.
* `lockObject(...)`: Resets tracking states, captures $q_{\text{init}}$, unprojects the screen tap coordinates to a 3D unit ray, extracts the SSD search template, and invokes YOLO/SAM to identify visual targets.
* `onSensorChanged(...)`: Reads sensor quaternions and triggers coordinate tracking state updates.
* `updateTrackingState()`: Rotates the locked ray into device space, projects it to 2D screen coordinates, handles out-of-FOV navigation boundaries, and shifts the bounding box limits in sync with device rotation.
* `onNewFrame(...)`: Receives analyzer bitmaps, throttles inferences (evaluating 1 out of every 4 frames to conserve power), and runs visual re-anchoring drift corrections.
* `cropMask(...)`: Scales bounding box limits and crops global masks into localized boundaries to minimize memory allocations on recompositions.

### 5.4 [`SpatialMath.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/SpatialMath.kt)
High-performance geometric calculations. Uses flat pre-allocated `FloatArray` outputs rather than returning new objects to guarantee zero allocation overhead.
* `multiplyQuaternions(q, p, result)`: Computes the Hamilton product of two quaternions.
* `rotateVectorByQuaternion(vector, quaternion, result)`: Rotates a 3D vector using the optimized Rodrigues formula.
* `rotateVectorByConjugateQuaternion(...)`: Performs vector rotation by the inverse quaternion.
* `unproject(...)`: Calculates focal length and returns a unit-length line-of-sight ray.
* `project(...)`: Performs perspective division and returns pixel coordinates.

### 5.5 [`VisualTemplateTracker.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/VisualTemplateTracker.kt)
Implementation of the Sum of Squared Differences (SSD) grayscale matching engine.
* `createTemplate(...)`: Crops a template window, converts RGB pixels to grayscale luminance values, and returns the array.
* `trackTemplate(...)`: Extracts candidate search windows, slides the template, executes early-exit branch checks, and returns the best matching offset.

### 5.6 [`YoloSegmentor.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/YoloSegmentor.kt)
Manages YOLOv8-seg TFLite execution.
* `segmentImage(...)`: Scales bitmaps to $640 \times 640 \times 3$, copies data into direct input ByteBuffers, runs the interpreter, evaluates 8400 anchors, filters boxes by class confidence, performs NMS, and combines coefficients with prototype masks.

### 5.7 [`MobileSamSegmentor.kt`](file:///d:/office/PointToExpose/app/src/main/java/com/space/pointtoexpose/MobileSamSegmentor.kt)
Manages MobileSAM TFLite execution.
* `segmentPoint(...)`: Scales bitmaps to $256 \times 256 \times 3$, maps pixels to `Height -> Channels -> Width` layout, embeds coordinates and labels, runs the interpreter, and applies a sigmoid threshold to output mask confidences.

---

## 6. Bluetooth RFCOMM Streaming Protocol

For remote operations, the application allows streaming live camera feeds from another device over Bluetooth.

```
       [Remote Camera Source]                          [Android Tracking App]
                 |                                               |
                 | --- RFCOMM Serial Port Profile (SPP) Stream ->|
                 |     Data chunks contain JPEG byte blocks      |
                 |                                               |
                 |                                               | -> Scan for SOI [0xFF, 0xD8]
                 |                                               | -> Scan for EOI [0xFF, 0xD9]
                 |                                               | -> Decode JPEG bytes to Bitmap
                 |                                               | -> Feed bitmap to Engine
```

1. **RFCOMM Connection:**
   The app establishes a Serial Port Profile (SPP) socket connection using the standard UUID:
   `00001101-0000-1000-8000-00805F9B34FB`
2. **JPEG Stream Reconstruction:**
   The socket stream receives continuous raw bytes in the background. The byte parser scans for JPEG marker boundaries:
   * **Start of Image (SOI):** `0xFF, 0xD8`
   * **End of Image (EOI):** `0xFF, 0xD9`
3. **Decoupled Delivery:**
   When a complete JPEG segment is found, it is decoded into a `Bitmap` in the background and delivered to the main thread's tracking engine using `engine.onNewFrame(bitmap)`.

---

## 7. Developer Onboarding & Build Configurations

Follow these steps to set up, build, and debug the codebase.

### 7.1 Prerequisites
* Android Studio (Koala or later recommended).
* Android SDK API Level 34.
* Kotlin Gradle Plugin compatible with Kotlin 2.0.0.
* Python 3.9+ with `pip` installed (only needed if re-exporting models).

### 7.2 Building the Project
Open the project root directory in Android Studio. Gradle will sync dependencies automatically.
Run the compilation task from the terminal to verify configurations:
```bash
./gradlew.bat compileDebugKotlin
```

### 7.3 Model Asset Verification
Ensure the following files exist in the assets folder:
* `app/src/main/assets/yolov8n-seg.tflite`
* `app/src/main/assets/mobile_sam.tflite`

If missing, run the conversion scripts to download and compile them from source:
```bash
python scratch/convert_tflite.py
```

### 7.4 Runtime Diagnostics
When debugging the application, monitor the Logcat outputs for:
* **`Interpreter` initialization issues:** Indicates that the GPU delegate or Select TF Ops fallback failed.
* **`Sensor.TYPE_GAME_ROTATION_VECTOR` availability:** Verify if the emulator or test device features hardware rotation vector sensors. Game rotation vector is used to bypass magnetic disturbances.
* **GC Pause times:** Verify that telemetry calculations and Rodrigues rotations do not cause garbage collection pauses.
