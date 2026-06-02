package com.space.pointtoexpose

import android.graphics.Bitmap
import androidx.compose.ui.geometry.Offset
import kotlin.math.max
import kotlin.math.min

/**
 * High-speed pure-Kotlin visual template tracking engine.
 * Employs grayscale Sum of Squared Differences (SSD) matching inside a localized search window
 * to correct IMU coordinate drift during physical device translation, completely bypassing OpenCV.
 */
object VisualTemplateTracker {

    /**
     * Extracts a grayscale luminance template from a source frame centered at (cx, cy).
     */
    fun createTemplate(frame: Bitmap, cx: Float, cy: Float, templateSize: Int = 32): IntArray? {
        val halfSize = templateSize / 2
        val left = max(0, (cx - halfSize).toInt())
        val top = max(0, (cy - halfSize).toInt())
        
        // Bounds checking
        if (left + templateSize > frame.width || top + templateSize > frame.height) {
            return null
        }

        val pixels = IntArray(templateSize * templateSize)
        frame.getPixels(pixels, 0, templateSize, left, top, templateSize, templateSize)

        // Convert RGB pixels to grayscale luminance array to speed up comparison by 3x
        val grayscale = IntArray(pixels.size)
        for (i in pixels.indices) {
            val pix = pixels[i]
            val r = (pix shr 16) and 0xFF
            val g = (pix shr 8) and 0xFF
            val b = pix and 0xFF
            // Fast integer luminance approximation: Y = (R + 2G + B) / 4
            grayscale[i] = (r + (g shl 1) + b) shr 2
        }
        
        return grayscale
    }

    /**
     * Searches for a matching visual template inside a localized search window of the current frame,
     * returning the updated screen coordinate Offset of the object center.
     */
    fun trackTemplate(
        frame: Bitmap,
        searchCx: Float,
        searchCy: Float,
        searchSize: Int = 112,
        template: IntArray,
        templateSize: Int = 32
    ): Offset? {
        val halfSearch = searchSize / 2
        
        // Ensure search window boundaries are clipped inside the frame
        val searchLeft = max(0, (searchCx - halfSearch).toInt())
        val searchTop = max(0, (searchCy - halfSearch).toInt())
        val actualSearchWidth = min(searchSize, frame.width - searchLeft)
        val actualSearchHeight = min(searchSize, frame.height - searchTop)

        if (actualSearchWidth < templateSize || actualSearchHeight < templateSize) {
            return null
        }

        // 1. Extract search window pixels
        val searchPixels = IntArray(actualSearchWidth * actualSearchHeight)
        frame.getPixels(searchPixels, 0, actualSearchWidth, searchLeft, searchTop, actualSearchWidth, actualSearchHeight)

        // Convert search window to grayscale luminance
        val searchGray = IntArray(searchPixels.size)
        for (i in searchPixels.indices) {
            val pix = searchPixels[i]
            val r = (pix shr 16) and 0xFF
            val g = (pix shr 8) and 0xFF
            val b = pix and 0xFF
            searchGray[i] = (r + (g shl 1) + b) shr 2
        }

        // 2. Sum of Squared Differences (SSD) Sliding Window Search
        var minSSD = Long.MAX_VALUE
        var bestU = 0
        var bestV = 0

        val maxU = actualSearchWidth - templateSize
        val maxV = actualSearchHeight - templateSize

        for (v in 0..maxV) {
            for (u in 0..maxU) {
                var ssd = 0L
                
                // Compare template block with candidate block in search window
                for (ty in 0 until templateSize) {
                    val templateRowOffset = ty * templateSize
                    val searchRowOffset = (v + ty) * actualSearchWidth + u
                    
                    for (tx in 0 until templateSize) {
                        val diff = template[templateRowOffset + tx] - searchGray[searchRowOffset + tx]
                        ssd += diff * diff
                    }
                    
                    // Early exit optimization: if current SSD exceeds the minimum found so far, prune this branch
                    if (ssd >= minSSD) break
                }

                if (ssd < minSSD) {
                    minSSD = ssd
                    bestU = u
                    bestV = v
                }
            }
        }

        // Return the best matching center coordinate in screen space
        val matchCx = searchLeft + bestU + templateSize / 2.0f
        val matchCy = searchTop + bestV + templateSize / 2.0f

        return Offset(matchCx, matchCy)
    }
}
