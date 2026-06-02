package com.space.pointtoexpose

import kotlin.math.sqrt
import kotlin.math.tan

/**
 * High-performance spatial math routines utilizing primitive scalar FloatArray structures
 * to completely eliminate GC allocations in high-frequency sensor/rendering loops.
 */
object SpatialMath {
    private const val FOV_DEG = 60.0f
    private val FOV_RAD_HALF = (30.0f * Math.PI / 180.0).toFloat()
    private val TAN_HALF_FOV = tan(FOV_RAD_HALF)

    /**
     * Multiplies two quaternions q and p, storing the result in the provided array.
     * Quaternions must be in [x, y, z, w] format.
     */
    fun multiplyQuaternions(q: FloatArray, p: FloatArray, result: FloatArray) {
        val qx = q[0]
        val qy = q[1]
        val qz = q[2]
        val qw = q[3]

        val px = p[0]
        val py = p[1]
        val pz = p[2]
        val pw = p[3]

        result[0] = qw * px + qx * pw + qy * pz - qz * py
        result[1] = qw * py - qx * pz + qy * pw + qz * px
        result[2] = qw * pz + qx * py - qy * px + qz * pw
        result[3] = qw * pw - qx * px - qy * py - qz * pz
    }

    /**
     * Rotates a 3D vector by a quaternion q, storing the result in the provided array.
     * Assumes quaternion is in [x, y, z, w] format.
     *
     * Uses the highly optimized formula:
     *   V' = V + 2 * q_vec x (q_vec x V + q_w * V)
     */
    fun rotateVectorByQuaternion(vector: FloatArray, quaternion: FloatArray, result: FloatArray) {
        val vx = vector[0]
        val vy = vector[1]
        val vz = vector[2]

        val qx = quaternion[0]
        val qy = quaternion[1]
        val qz = quaternion[2]
        val qw = quaternion[3]

        // t = 2 * (q_vec x V)
        val tx = 2.0f * (qy * vz - qz * vy)
        val ty = 2.0f * (qz * vx - qx * vz)
        val tz = 2.0f * (qx * vy - qy * vx)

        // V' = V + q_w * t + q_vec x t
        result[0] = vx + qw * tx + (qy * tz - qz * ty)
        result[1] = vy + qw * ty + (qz * tx - qx * tz)
        result[2] = vz + qw * tz + (qx * ty - qy * tx)
    }

    /**
     * Rotates a 3D vector by the conjugate of a quaternion q, storing the result in the provided array.
     * Equivalent to rotating by the inverse of a normalized quaternion: q* = [-qx, -qy, -qz, qw].
     */
    fun rotateVectorByConjugateQuaternion(vector: FloatArray, quaternion: FloatArray, result: FloatArray) {
        val vx = vector[0]
        val vy = vector[1]
        val vz = vector[2]

        // Negate the vector part for the conjugate
        val qx = -quaternion[0]
        val qy = -quaternion[1]
        val qz = -quaternion[2]
        val qw = quaternion[3]

        // t = 2 * (q_vec_conj x V)
        val tx = 2.0f * (qy * vz - qz * vy)
        val ty = 2.0f * (qz * vx - qx * vz)
        val tz = 2.0f * (qx * vy - qy * vx)

        // V' = V + q_w * t + q_vec_conj x t
        result[0] = vx + qw * tx + (qy * tz - qz * ty)
        result[1] = vy + qw * ty + (qz * tx - qx * tz)
        result[2] = vz + qw * tz + (qx * ty - qy * tx)
    }

    /**
     * Unprojects 2D screen coordinates into a normalized 3D ray in Camera Space.
     * Screen width and height are used to define the focal length dynamically.
     * Camera space: Z points out of the screen (towards user), so viewing direction is down -Z.
     * X points right, Y points up.
     */
    fun unproject(tapX: Float, tapY: Float, width: Float, height: Float, result: FloatArray) {
        val cx = width / 2.0f
        val cy = height / 2.0f

        // Invert Y coordinate since Android screen coordinates start at top-left (Y down),
        // but camera space Y points up.
        val xNorm = tapX - cx
        val yNorm = cy - tapY

        // Vertical focal length in pixels
        val fy = cy / TAN_HALF_FOV

        // Vector in camera space pointing from camera center to tap coordinate
        val rx = xNorm
        val ry = yNorm
        val rz = -fy // viewing direction is along -Z axis

        // Normalize to a unit vector
        val len = sqrt(rx * rx + ry * ry + rz * rz)
        if (len > 0f) {
            result[0] = rx / len
            result[1] = ry / len
            result[2] = rz / len
        } else {
            result[0] = 0f
            result[1] = 0f
            result[2] = -1f
        }
    }

    /**
     * Projects a 3D point in Camera Space onto 2D screen coordinates.
     * Returns true if the projected coordinate is within screen viewport boundaries.
     */
    fun project(xc: Float, yc: Float, zc: Float, width: Float, height: Float, result: FloatArray): Boolean {
        val cx = width / 2.0f
        val cy = height / 2.0f
        val fy = cy / TAN_HALF_FOV

        val depth = -zc // zc is negative in front of camera
        if (depth <= 0.001f) {
            // Point is behind the camera plane
            result[0] = cx
            result[1] = cy
            return false
        }

        // Perspective division and center adjustment
        val px = fy * (xc / depth) + cx
        val py = cy - fy * (yc / depth)

        result[0] = px
        result[1] = py

        // Determine if inside screen boundaries
        return px >= 0f && px <= width && py >= 0f && py <= height
    }
}
