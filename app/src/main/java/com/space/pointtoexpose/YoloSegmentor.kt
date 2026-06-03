package com.space.pointtoexpose

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Highly optimized YOLO Instance Segmentor TFLite execution engine.
 * Decodes bounding boxes, class labels, and prototype mask coefficients to produce
 * high-performance spatial tracking inputs.
 */
class YoloSegmentor(private val context: Context) {

    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null

    val isLoaded: Boolean
        get() = interpreter != null

    // COCO 80 Class Names
    private val classes = arrayOf(
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"
    )

    init {
        try {
            val options = Interpreter.Options().apply {
                try {
                    gpuDelegate = GpuDelegate()
                    addDelegate(gpuDelegate)
                } catch (e: Throwable) {
                    // Catch native loading errors (UnsatisfiedLinkError / NoClassDefFoundError) and fallback to CPU
                    setNumThreads(4)
                }
            }
            // Load bundled yolov8n-seg.tflite model file
            interpreter = Interpreter(loadModelFile(context, "yolov8n-seg.tflite"), options)
        } catch (e: Throwable) {
            e.printStackTrace()
        }
    }

    /**
     * Executes real-time YOLO Instance Segmentation on a frame Bitmap.
     * Standard YOLO-seg models take a 640x640 input and output boxes and prototype masks.
     */
    fun segmentImage(bitmap: Bitmap, confThreshold: Float = 0.35f, nmsThreshold: Float = 0.45f): List<SegmentedObject> {
        val tflite = interpreter ?: return emptyList()

        // 1. Pre-process frame: scale to model's 640x640 dimension and convert to normalized Float32 ByteBuffer
        val inputBuffer = ByteBuffer.allocateDirect(1 * 640 * 640 * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }

        val resizedBitmap = Bitmap.createScaledBitmap(bitmap, 640, 640, true)
        val intValues = IntArray(640 * 640)
        resizedBitmap.getPixels(intValues, 0, 640, 0, 0, 640, 640)
        
        inputBuffer.rewind()
        for (i in 0 until 640 * 640) {
            val pixel = intValues[i]
            val r = ((pixel shr 16) and 0xFF) / 255.0f
            val g = ((pixel shr 8) and 0xFF) / 255.0f
            val b = (pixel and 0xFF) / 255.0f
            
            inputBuffer.putFloat(r)
            inputBuffer.putFloat(g)
            inputBuffer.putFloat(b)
        }

        // 2. Prepare output tensors
        // Output 0: Box coordinates + 80 class confidence scores + 32 mask coefficients [1, 116, 8400]
        val output0 = Array(1) { Array(116) { FloatArray(8400) } }
        // Output 1: Prototype masks [1, 160, 160, 32] (converted layout format)
        val output1 = Array(1) { Array(160) { Array(160) { FloatArray(32) } } }

        val outputs = mapOf(
            0 to output0,
            1 to output1
        )

        // 3. Run Inference
        try {
            tflite.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)
        } catch (e: Throwable) {
            e.printStackTrace()
            return emptyList()
        }

        // 4. Post-processing: Parse outputs
        val candidates = ArrayList<SegmentCandidate>()

        // Scan the 8400 candidate anchors
        for (b in 0 until 8400) {
            // Find class ID with maximum score in indices [4..83]
            var maxClassScore = 0.0f
            var maxClassId = -1
            for (c in 0 until 80) {
                val score = output0[0][4 + c][b]
                if (score > maxClassScore) {
                    maxClassScore = score
                    maxClassId = c
                }
            }

            // Keep boxes meeting the confidence threshold
            if (maxClassScore >= confThreshold && maxClassId != -1) {
                val cx = output0[0][0][b]
                val cy = output0[0][1][b]
                val w = output0[0][2][b]
                val h = output0[0][3][b]

                val left = cx - w / 2f
                val top = cy - h / 2f
                val right = cx + w / 2f
                val bottom = cy + h / 2f

                // Extract mask coefficients [84..115]
                val coeffs = FloatArray(32)
                for (i in 0 until 32) {
                    coeffs[i] = output0[0][84 + i][b]
                }

                candidates.add(
                    SegmentCandidate(
                        classId = maxClassId,
                        confidence = maxClassScore,
                        box = RectF(left, top, right, bottom),
                        maskCoeffs = coeffs
                    )
                )
            }
        }

        // 5. Execute Non-Maximum Suppression (NMS) to remove duplicates
        val nmsObjects = runNMS(candidates, nmsThreshold)

        // 6. Generate exact segmentation masks for the NMS winners
        val resultObjects = ArrayList<SegmentedObject>()
        for (cand in nmsObjects) {
            val mask = FloatArray(160 * 160)

            // Linear combination of coefficients with the 32 prototype masks:
            // Sigmoid(Sum(coeff_i * proto_mask_i))
            for (y in 0 until 160) {
                for (x in 0 until 160) {
                    var sum = 0f
                    for (i in 0 until 32) {
                        sum += cand.maskCoeffs[i] * output1[0][y][x][i]
                    }
                    mask[y * 160 + x] = sigmoid(sum)
                }
            }

            resultObjects.add(
                SegmentedObject(
                    classId = cand.classId,
                    className = classes.getOrElse(cand.classId) { "unknown" },
                    confidence = cand.confidence,
                    boundingBox = cand.box,
                    mask = mask
                )
            )
        }

        return resultObjects
    }

    /**
     * Standard Non-Maximum Suppression algorithm to prune overlapping bounding boxes.
     */
    private fun runNMS(candidates: List<SegmentCandidate>, nmsThreshold: Float): List<SegmentCandidate> {
        val sortedCandidates = candidates.sortedByDescending { it.confidence }
        val active = BooleanArray(sortedCandidates.size) { true }
        val result = ArrayList<SegmentCandidate>()

        for (i in sortedCandidates.indices) {
            if (active[i]) {
                val winner = sortedCandidates[i]
                result.add(winner)
                for (j in i + 1 until sortedCandidates.size) {
                    if (active[j]) {
                        val other = sortedCandidates[j]
                        if (boxIoU(winner.box, other.box) >= nmsThreshold) {
                            active[j] = false
                        }
                    }
                }
            }
        }
        return result
    }

    private fun boxIoU(a: RectF, b: RectF): Float {
        val intersectionLeft = max(a.left, b.left)
        val intersectionTop = max(a.top, b.top)
        val intersectionRight = min(a.right, b.right)
        val intersectionBottom = min(a.bottom, b.bottom)

        val intersectionArea = max(0f, intersectionRight - intersectionLeft) *
                max(0f, intersectionBottom - intersectionTop)

        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        val unionArea = areaA + areaB - intersectionArea

        return if (unionArea > 0f) intersectionArea / unionArea else 0f
    }

    private fun sigmoid(x: Float): Float {
        return 1.0f / (1.0f + exp(-x.toDouble()).toFloat())
    }

    private fun loadModelFile(context: Context, modelPath: String): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(modelPath)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    fun close() {
        interpreter?.close()
        gpuDelegate?.close()
    }

    // Helper classes representing candidates and fully processed detections
    private data class SegmentCandidate(
        val classId: Int,
        val confidence: Float,
        val box: RectF,
        val maskCoeffs: FloatArray
    )
}

data class SegmentedObject(
    val classId: Int,
    val className: String,
    val confidence: Float,
    val boundingBox: RectF, // bounding box relative to model frame input 640x640
    val mask: FloatArray // 160x160 resolution raw segment mask values [0..1]
)
