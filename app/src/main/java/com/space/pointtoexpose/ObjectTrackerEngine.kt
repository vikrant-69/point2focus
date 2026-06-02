package com.space.pointtoexpose

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import android.graphics.Bitmap
import android.graphics.RectF
import kotlin.math.atan2
import kotlin.math.sqrt


/**
 * High-performance, low-power state lifecycle engine that monitors hardware rotation sensors,
 * transforms spatial coordinate vectors, and exposes tracking coordinates using Compose State.
 */
class ObjectTrackerEngine(private val context: Context) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val rotationSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)

    // Pre-allocated FloatArrays to prevent GC thrashing inside high-frequency sensor updates
    private val qCurrent = FloatArray(4) { 0f }
    private val qInit = FloatArray(4) { 0f }
    private val vWorld = FloatArray(3) { 0f }
    private val vDeviceCurrent = FloatArray(3) { 0f }
    private val vCamTemp = FloatArray(3) { 0f }
    private val projResultTemp = FloatArray(2) { 0f }

    // Screen dimensions (cached and updated dynamically)
    private var screenWidth = 0f
    private var screenHeight = 0f

    // Exposed tracking states observed by the Compose UI
    var isLocked by mutableStateOf(false)
        private set

    var projectedScreenX by mutableStateOf(0f)
        private set

    var projectedScreenY by mutableStateOf(0f)
        private set

    var isWithinFOV by mutableStateOf(false)
        private set

    var outOfFovAngle by mutableStateOf(0f)
        private set

    // Real-time telemetry values for UI overlay display
    var telemetryCamX by mutableStateOf(0f)
        private set
    var telemetryCamY by mutableStateOf(0f)
        private set
    var telemetryCamZ by mutableStateOf(0f)
        private set

    var telemetryWorldX by mutableStateOf(0f)
        private set
    var telemetryWorldY by mutableStateOf(0f)
        private set
    var telemetryWorldZ by mutableStateOf(0f)
        private set

    var telemetryDeviceX by mutableStateOf(0f)
        private set
    var telemetryDeviceY by mutableStateOf(0f)
        private set
    var telemetryDeviceZ by mutableStateOf(0f)
        private set

    var telemetryQuatX by mutableStateOf(0f)
        private set
    var telemetryQuatY by mutableStateOf(0f)
        private set
    var telemetryQuatZ by mutableStateOf(0f)
        private set
    var telemetryQuatW by mutableStateOf(1f)
        private set

    // Visual tracking states
    private var yoloSegmentor: YoloSegmentor? = null
    private var lockedClassId = -1
    var lockedClassName by mutableStateOf("")
        private set
    private var lockedTemplate: IntArray? = null
    private val templateSize = 32
    private var frameCounter = 0

    // Dynamic bounding box coordinates mapped to screen space
    var boxLeft by mutableStateOf(0f)
        private set
    var boxTop by mutableStateOf(0f)
        private set
    var boxRight by mutableStateOf(0f)
        private set
    var boxBottom by mutableStateOf(0f)
        private set

    // Tracking mode toggle (YOLO vs SAM)
    var trackingMode by mutableStateOf(TrackingMode.YOLO)

    // Segmented mask outputs for HUD highlight overlay
    var lockedMask by mutableStateOf<FloatArray?>(null)
        private set
    var maskWidth by mutableStateOf(160)
        private set
    var maskHeight by mutableStateOf(160)
        private set

    private var mobileSamSegmentor: MobileSamSegmentor? = null

    val isYoloLoaded: Boolean
        get() {
            if (yoloSegmentor == null) {
                yoloSegmentor = YoloSegmentor(context)
            }
            return yoloSegmentor?.isLoaded == true
        }

    val isSamLoaded: Boolean
        get() {
            if (mobileSamSegmentor == null) {
                mobileSamSegmentor = MobileSamSegmentor(context)
            }
            return mobileSamSegmentor?.isLoaded == true
        }





    /**
     * Start listening to the game rotation vector sensor.
     * Uses SensorManager.SENSOR_DELAY_GAME (20ms/50Hz) for highly responsive and fluid updates.
     */
    fun startTracking() {
        rotationSensor?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    /**
     * Stop listening to the sensor to conserve system power when the screen is not active.
     */
    fun stopTracking() {
        sensorManager.unregisterListener(this)
    }

    /**
     * Reset the locking engine to an unlocked state.
     */
    fun unlock() {
        isLocked = false
        isWithinFOV = false
        lockedMask = null
        lockedClassName = ""
    }

    /**
     * Locks onto the 3D ray corresponding to the screen coordinates tapped by the user.
     * Captures the baseline relative world vector:
     *   V_world = q_init ⊗ V_cam ⊗ q_init⁻¹
     * Also analyzes the captured frame with either YOLO or SAM segmentors depending on trackingMode.
     */
    fun lockObject(tapX: Float, tapY: Float, width: Float, height: Float, frame: Bitmap) {
        if (width <= 0f || height <= 0f) return
        
        screenWidth = width
        screenHeight = height

        // 1. Unproject the 2D pixel tap coordinates into a 3D unit ray in camera space
        SpatialMath.unproject(tapX, tapY, width, height, vCamTemp)

        // 2. Lock the current orientation quaternion as the baseline qInit
        System.arraycopy(qCurrent, 0, qInit, 0, 4)

        // 3. Project the camera-space unit ray into the fixed relative world frame:
        // V_world = q_init ⊗ V_cam ⊗ q_init⁻¹
        SpatialMath.rotateVectorByQuaternion(vCamTemp, qInit, vWorld)

        // 4. Save visual states for visual tracking correction
        // Extract a local pixel luminance template around the tap coordinate
        lockedTemplate = VisualTemplateTracker.createTemplate(frame, tapX, tapY, templateSize)

        lockedClassId = -1
        lockedClassName = ""
        lockedMask = null

        if (trackingMode == TrackingMode.YOLO) {
            // Run YOLO Segmentor to see if we tapped inside a COCO class object bounding box
            val segmentor = yoloSegmentor ?: YoloSegmentor(context).also { yoloSegmentor = it }
            val detections = try {
                segmentor.segmentImage(frame)
            } catch (e: Exception) {
                emptyList()
            }
            
            // Map tap point to 640x640 model coordinate space
            val modelTapX = tapX * 640f / width
            val modelTapY = tapY * 640f / height

            var bestConfidence = 0f
            var bestObj: SegmentedObject? = null
            for (obj in detections) {
                if (obj.boundingBox.contains(modelTapX, modelTapY)) {
                    if (obj.confidence > bestConfidence) {
                        bestConfidence = obj.confidence
                        bestObj = obj
                        lockedClassId = obj.classId
                        lockedClassName = obj.className.uppercase()
                    }
                }
            }

            if (bestObj != null) {
                // Set box coordinates using the YOLO detected boundary scaled to screen size
                boxLeft = bestObj.boundingBox.left * screenWidth / 640f
                boxTop = bestObj.boundingBox.top * screenHeight / 640f
                boxRight = bestObj.boundingBox.right * screenWidth / 640f
                boxBottom = bestObj.boundingBox.bottom * screenHeight / 640f
                
                // Crop and expose YOLO segment mask
                cropMask(bestObj.mask, 160, 160, bestObj.boundingBox, 640f)
            } else {
                lockedClassName = "CUSTOM_OBJECT"
                // Set a square bounding box centered around the tap coordinate
                boxLeft = tapX - 50f
                boxTop = tapY - 50f
                boxRight = tapX + 50f
                boxBottom = tapY + 50f
            }
        } else {
            // Run MobileSAM Segmentor on the tap prompt point
            val sam = mobileSamSegmentor ?: MobileSamSegmentor(context).also { mobileSamSegmentor = it }
            val mask = try {
                sam.segmentPoint(frame, tapX, tapY, width, height)
            } catch (e: Exception) {
                null
            }

            if (mask != null) {
                lockedClassName = "SAM_OBJECT"

                // Find the bounding box limits of the SAM mask pixels exceeding 0.5 threshold
                var minX = 256f; var maxX = 0f; var minY = 256f; var maxY = 0f
                for (y in 0 until 256) {
                    for (x in 0 until 256) {
                        if (mask[y * 256 + x] > 0.5f) {
                            if (x < minX) minX = x.toFloat()
                            if (x > maxX) maxX = x.toFloat()
                            if (y < minY) minY = y.toFloat()
                            if (y > maxY) maxY = y.toFloat()
                        }
                    }
                }

                if (maxX > minX && maxY > minY) {
                    boxLeft = minX * screenWidth / 256f
                    boxTop = minY * screenHeight / 256f
                    boxRight = maxX * screenWidth / 256f
                    boxBottom = maxY * screenHeight / 256f
                    
                    // Crop and expose SAM segment mask
                    cropMask(mask, 256, 256, RectF(minX, minY, maxX, maxY), 256f)
                } else {
                    boxLeft = tapX - 50f
                    boxTop = tapY - 50f
                    boxRight = tapX + 50f
                    boxBottom = tapY + 50f
                    lockedMask = null
                }
            } else {
                // Fallback if SAM fails
                lockedClassName = "CUSTOM_OBJECT"
                boxLeft = tapX - 50f
                boxTop = tapY - 50f
                boxRight = tapX + 50f
                boxBottom = tapY + 50f
            }
        }

        // Set initial projected coordinates immediately to prevent first-frame displacement jumps
        projectedScreenX = tapX
        projectedScreenY = tapY

        // Capture initial telemetry vectors
        telemetryCamX = vCamTemp[0]
        telemetryCamY = vCamTemp[1]
        telemetryCamZ = vCamTemp[2]
        
        telemetryWorldX = vWorld[0]
        telemetryWorldY = vWorld[1]
        telemetryWorldZ = vWorld[2]

        isLocked = true
        frameCounter = 0
        updateTrackingState()
    }

    /**
     * Updates screen dimensions on configuration changes (e.g. rotation/resizing).
     */
    fun updateScreenDimensions(width: Float, height: Float) {
        screenWidth = width
        screenHeight = height
        if (isLocked) {
            updateTrackingState()
        }
    }

    override fun onSensorChanged(event: SensorEvent?) {
        if (event == null || event.sensor.type != Sensor.TYPE_GAME_ROTATION_VECTOR) return

        // Sensor.TYPE_GAME_ROTATION_VECTOR returns a rotation quaternion [x, y, z, w].
        // Ensure standard quaternion parsing, handling older versions where w might be omitted.
        if (event.values.size >= 4) {
            qCurrent[0] = event.values[0]
            qCurrent[1] = event.values[1]
            qCurrent[2] = event.values[2]
            qCurrent[3] = event.values[3]
        } else {
            // w = sqrt(1 - x^2 - y^2 - z^2)
            val x = event.values[0]
            val y = event.values[1]
            val z = event.values[2]
            qCurrent[0] = x
            qCurrent[1] = y
            qCurrent[2] = z
            val wSquare = 1.0f - (x * x + y * y + z * z)
            qCurrent[3] = if (wSquare > 0f) sqrt(wSquare) else 0f
        }

        // Update raw sensor quaternion telemetry on every sensor event
        telemetryQuatX = qCurrent[0]
        telemetryQuatY = qCurrent[1]
        telemetryQuatZ = qCurrent[2]
        telemetryQuatW = qCurrent[3]

        if (isLocked) {
            updateTrackingState()
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
        // Not required for rotation vector sensors
    }

    /**
     * Performs continuous tracking calculations:
     *   1. Project the locked relative world vector back to the current device frame:
     *      V_device_current = q_current ⊗ V_world ⊗ q_current⁻¹
     *   2. Perform perspective projection onto the 2D screen viewport.
     *   3. Evaluate if coordinates lie inside the screen boundary and indicate depth in front of the lens.
     */
    private fun updateTrackingState() {
        if (screenWidth <= 0f || screenHeight <= 0f) return

        // 1. Rotate the locked relative world vector back into the current moving camera frame
        SpatialMath.rotateVectorByConjugateQuaternion(vWorld, qCurrent, vDeviceCurrent)

        // Capture current device space tracking vector
        telemetryDeviceX = vDeviceCurrent[0]
        telemetryDeviceY = vDeviceCurrent[1]
        telemetryDeviceZ = vDeviceCurrent[2]

        val xc = vDeviceCurrent[0]
        val yc = vDeviceCurrent[1]
        val zc = vDeviceCurrent[2]

        // 2. Since Z-axis points out of the screen, zc < 0 indicates the target is in front of the camera.
        if (zc < 0f) {
            // Project the 3D point in camera space to screen pixels
            val isInsideScreen = SpatialMath.project(xc, yc, zc, screenWidth, screenHeight, projResultTemp)

            if (isInsideScreen) {
                // Calculate movement offset, avoiding absolute coordinate jumps on initialization
                val dx = if (projectedScreenX == 0f) 0f else projResultTemp[0] - projectedScreenX
                val dy = if (projectedScreenY == 0f) 0f else projResultTemp[1] - projectedScreenY

                projectedScreenX = projResultTemp[0]
                projectedScreenY = projResultTemp[1]

                // Dynamically translate the bounding box at 60Hz in sync with device rotation
                boxLeft += dx
                boxTop += dy
                boxRight += dx
                boxBottom += dy

                isWithinFOV = true
            } else {
                isWithinFOV = false
                // Calculate out-of-FOV polar arrow angle: atan2(-yc, xc)
                outOfFovAngle = atan2(-yc, xc)
            }
        } else {
            // Target is behind the device/camera plane
            isWithinFOV = false
            // Calculate out-of-FOV polar arrow angle: atan2(-yc, xc)
            outOfFovAngle = atan2(-yc, xc)
        }
    }

    /**
     * Receives camera frame updates periodically (at 5-10Hz) to perform visual re-anchoring correction.
     */
    fun onNewFrame(bitmap: Bitmap) {
        if (!isLocked) {
            // Pre-initialize the segmentors lazily when idle so they are warm
            if (yoloSegmentor == null) {
                yoloSegmentor = YoloSegmentor(context)
            }
            if (mobileSamSegmentor == null && trackingMode == TrackingMode.SAM) {
                mobileSamSegmentor = MobileSamSegmentor(context)
            }
            return
        }

        // Throttle processing: only analyze every 4th frame (~5-7Hz depending on ImageAnalyzer rate)
        frameCounter++
        if (frameCounter % 4 != 0) return

        if (trackingMode == TrackingMode.YOLO && lockedClassId != -1) {
            // 1. YOLO-based tracking correction
            val segmentor = yoloSegmentor ?: return
            val detections = try {
                segmentor.segmentImage(bitmap)
            } catch (e: Exception) {
                emptyList()
            }

            var bestMatch: SegmentedObject? = null
            var minDistance = Float.MAX_VALUE

            val projectedX = projectedScreenX
            val projectedY = projectedScreenY

            // Find detection of same class nearest to our projected IMU target reticle
            for (obj in detections) {
                if (obj.classId == lockedClassId) {
                    val boxCx = (obj.boundingBox.left + obj.boundingBox.right) / 2f * screenWidth / 640f
                    val boxCy = (obj.boundingBox.top + obj.boundingBox.bottom) / 2f * screenHeight / 640f

                    val dx = boxCx - projectedX
                    val dy = boxCy - projectedY
                    val dist = sqrt(dx * dx + dy * dy)

                    if (dist < minDistance && dist < 160f) { // Within 160px proximity
                        minDistance = dist
                        bestMatch = obj
                    }
                }
            }

            if (bestMatch != null) {
                val matchLeft = bestMatch.boundingBox.left * screenWidth / 640f
                val matchTop = bestMatch.boundingBox.top * screenHeight / 640f
                val matchRight = bestMatch.boundingBox.right * screenWidth / 640f
                val matchBottom = bestMatch.boundingBox.bottom * screenHeight / 640f

                // Re-align the bounding box with the newly segment-detected visual boundary
                boxLeft = matchLeft
                boxTop = matchTop
                boxRight = matchRight
                boxBottom = matchBottom

                // Crop and update continuous segment mask overlay
                cropMask(bestMatch.mask, 160, 160, bestMatch.boundingBox, 640f)

                val boxCx = (matchLeft + matchRight) / 2f
                val boxCy = (matchTop + matchBottom) / 2f
                reanchorTarget(boxCx, boxCy)
            } else {
                // Secondary Fallback: if YOLO misses, run local pixel template matching!
                runTemplateFallback(bitmap)
            }
        } else {
            // 2. Pure Template matching tracking correction (used for SAM point locks and fallbacks)
            runTemplateFallback(bitmap)
        }
    }

    private fun runTemplateFallback(bitmap: Bitmap) {
        val template = lockedTemplate ?: return
        val px = projectedScreenX
        val py = projectedScreenY

        val matchPos = VisualTemplateTracker.trackTemplate(
            frame = bitmap,
            searchCx = px,
            searchCy = py,
            searchSize = 120,
            template = template,
            templateSize = templateSize
        )

        if (matchPos != null) {
            reanchorTarget(matchPos.x, matchPos.y)
        }
    }

    /**
     * Corrects the locked 3D world vector so that under the current camera orientation,
     * the projected target maps exactly back to the visually corrected screen pixel coordinates.
     */
    private fun reanchorTarget(visualX: Float, visualY: Float) {
        val vCamVisual = FloatArray(3)
        // 1. Unproject the true visual screen coordinates into current Camera Space
        SpatialMath.unproject(visualX, visualY, screenWidth, screenHeight, vCamVisual)
        // 2. Re-project into the fixed World Frame using the current orientation
        // V_world = q_current ⊗ V_cam_visual ⊗ q_current⁻¹
        SpatialMath.rotateVectorByQuaternion(vCamVisual, qCurrent, vWorld)
    }

    /**
     * Crops a global segmentation mask down to the region of interest defined by the bounding box.
     */
    private fun cropMask(globalMask: FloatArray, maskW: Int, maskH: Int, box: RectF, modelSize: Float) {
        val scale = maskW.toFloat() / modelSize
        val mLeft = (box.left * scale).toInt().coerceIn(0, maskW - 1)
        val mRight = (box.right * scale).toInt().coerceIn(mLeft, maskW - 1)
        val mTop = (box.top * scale).toInt().coerceIn(0, maskH - 1)
        val mBottom = (box.bottom * scale).toInt().coerceIn(mTop, maskH - 1)

        val croppedW = mRight - mLeft + 1
        val croppedH = mBottom - mTop + 1

        if (croppedW > 0 && croppedH > 0) {
            val cropped = FloatArray(croppedW * croppedH)
            for (y in 0 until croppedH) {
                val globalY = mTop + y
                for (x in 0 until croppedW) {
                    val globalX = mLeft + x
                    cropped[y * croppedW + x] = globalMask[globalY * maskW + globalX]
                }
            }
            lockedMask = cropped
            maskWidth = croppedW
            maskHeight = croppedH
        } else {
            lockedMask = null
        }
    }
}

enum class TrackingMode {
    YOLO, SAM
}

