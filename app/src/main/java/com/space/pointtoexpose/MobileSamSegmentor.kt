package com.space.pointtoexpose

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp

/**
 * High-performance promptable MobileSAM TFLite execution engine.
 * Takes a tap coordinate [tapX, tapY] and segment-locks the exact custom silhouette of the target.
 */
class MobileSamSegmentor(private val context: Context) {
    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null

    val isLoaded: Boolean
        get() = interpreter != null

    init {
        try {
            val options = Interpreter.Options().apply {
                try {
                    gpuDelegate = GpuDelegate()
                    addDelegate(gpuDelegate)
                } catch (e: Throwable) {
                    // Fallback to standard CPU multi-threading
                    setNumThreads(4)
                }
            }
            // Load bundled mobile_sam.tflite model file
            interpreter = Interpreter(loadModelFile(context, "mobile_sam.tflite"), options)
        } catch (e: Throwable) {
            e.printStackTrace()
        }
    }

    /**
     * Segments the object located at (tapX, tapY) using point prompts.
     * Returns a 256x256 float array representing mask confidences [0..1].
     */
    fun segmentPoint(bitmap: Bitmap, tapX: Float, tapY: Float, width: Float, height: Float): FloatArray? {
        val tflite = interpreter ?: return null

        // 1. Pre-process image: scale to 256x256 and convert to float buffer
        val inputImage = ByteBuffer.allocateDirect(1 * 256 * 256 * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
        val resized = Bitmap.createScaledBitmap(bitmap, 256, 256, true)
        val intValues = IntArray(256 * 256)
        resized.getPixels(intValues, 0, 256, 0, 0, 256, 256)

        inputImage.rewind()
        for (y in 0 until 256) {
            // R channel
            for (x in 0 until 256) {
                val pixel = intValues[y * 256 + x]
                val r = ((pixel shr 16) and 0xFF) / 255.0f
                inputImage.putFloat(r)
            }
            // G channel
            for (x in 0 until 256) {
                val pixel = intValues[y * 256 + x]
                val g = ((pixel shr 8) and 0xFF) / 255.0f
                inputImage.putFloat(g)
            }
            // B channel
            for (x in 0 until 256) {
                val pixel = intValues[y * 256 + x]
                val b = (pixel and 0xFF) / 255.0f
                inputImage.putFloat(b)
            }
        }

        // 2. Input 1: Point coordinates mapped to 256x256 space [1, 1, 2]
        val normX = tapX * 256f / width
        val normY = tapY * 256f / height
        val coords = floatArrayOf(normX, normY)

        // 3. Input 2: Point labels [1, 1] (1.0f indicates a foreground point prompt)
        val labels = floatArrayOf(1.0f)

        // 4. Output: [1, 1, 256, 256] raw mask logits
        val output = Array(1) { Array(1) { Array(256) { FloatArray(256) } } }

        val inputs = arrayOf(inputImage, coords, labels)
        val outputs = mapOf(0 to output)

        // 5. Run Inference
        try {
            tflite.runForMultipleInputsOutputs(inputs, outputs)
        } catch (e: Throwable) {
            e.printStackTrace()
            return null
        }

        // 6. Post-process: flatten and apply sigmoid thresholding
        val flatMask = FloatArray(256 * 256)
        for (y in 0 until 256) {
            for (x in 0 until 256) {
                val sum = output[0][0][y][x]
                flatMask[y * 256 + x] = sigmoid(sum)
            }
        }
        return flatMask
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
}
