package com.space.pointtoexpose

import android.content.Context
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraControl
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.compose.animation.core.*
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import java.net.URL
import java.net.HttpURLConnection
import java.io.BufferedInputStream
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.unit.IntOffset

import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothSocket

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat

@Composable
fun MainTrackingScreen() {
    val context = LocalContext.current
    
    // Multi-permission array for Camera + Bluetooth
    val permissionsToRequest = remember {
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) {
            arrayOf(
                android.Manifest.permission.CAMERA,
                android.Manifest.permission.BLUETOOTH_CONNECT,
                android.Manifest.permission.BLUETOOTH_SCAN
            )
        } else {
            arrayOf(
                android.Manifest.permission.CAMERA,
                android.Manifest.permission.ACCESS_FINE_LOCATION
            )
        }
    }

    var permissionsState by remember {
        mutableStateOf(
            permissionsToRequest.associateWith { permission ->
                ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED
            }
        )
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        permissionsState = results
    }

    val hasCameraPermission = permissionsState[android.Manifest.permission.CAMERA] == true
    val hasBluetoothPermission = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) {
        permissionsState[android.Manifest.permission.BLUETOOTH_CONNECT] == true
    } else {
        true
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF0F1016))
    ) {
        if (hasCameraPermission) {
            CameraTrackerLayout(
                context = context,
                hasBluetoothPermission = hasBluetoothPermission,
                onRequestBluetoothPermission = {
                    permissionLauncher.launch(permissionsToRequest)
                }
            )
        } else {
            PermissionRequestLayout {
                permissionLauncher.launch(permissionsToRequest)
            }
        }
    }
}

@Composable
fun PermissionRequestLayout(onRequestPermission: () -> Unit) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .padding(24.dp),
        contentAlignment = Alignment.Center
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
            modifier = Modifier
                .fillMaxWidth()
                .background(Color(0xFF161824), shape = RoundedCornerShape(24.dp))
                .border(1.dp, Color(0xFF2E3248), shape = RoundedCornerShape(24.dp))
                .padding(32.dp)
        ) {
            Text(
                text = "Spatial Lock Tracker",
                fontSize = 24.sp,
                fontWeight = FontWeight.Bold,
                color = Color.White,
                textAlign = TextAlign.Center
            )
            
            Spacer(modifier = Modifier.height(16.dp))
            
            Text(
                text = "We require Camera and Bluetooth permissions to capture frames locally or stream from remote device, overlaying silhouettes onto your tracked targets.",
                fontSize = 14.sp,
                color = Color(0xFFA0A5C0),
                textAlign = TextAlign.Center,
                lineHeight = 20.sp
            )

            Spacer(modifier = Modifier.height(32.dp))

            Button(
                onClick = onRequestPermission,
                colors = ButtonDefaults.buttonColors(
                    containerColor = Color.Transparent
                ),
                contentPadding = PaddingValues(),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(50.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(
                        Brush.horizontalGradient(
                            colors = listOf(Color(0xFF00FF66), Color(0xFF00BFFF))
                        )
                    )
            ) {
                Text(
                    text = "Grant Required Permissions",
                    fontSize = 16.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color(0xFF0F1016)
                )
            }
        }
    }
}

@Composable
fun CameraTrackerLayout(
    context: Context,
    hasBluetoothPermission: Boolean,
    onRequestBluetoothPermission: () -> Unit
) {
    val lifecycleOwner = LocalLifecycleOwner.current
    
    // Initialize ObjectTrackerEngine
    val engine = remember { ObjectTrackerEngine(context) }
    
    // Manage sensor lifecycle relative to the UI visibility
    DisposableEffect(Unit) {
        engine.startTracking()
        onDispose {
            engine.stopTracking()
        }
    }

    var size by remember { mutableStateOf(IntSize.Zero) }

    // Pre-create the PreviewView and remember it, so it's not recreated on recompositions
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    // Reference to the active camera controller to dynamically adjust focus and metering (AE)
    var cameraControl by remember { mutableStateOf<CameraControl?>(null) }

    // Stream control states
    var isRemoteMode by remember { mutableStateOf(false) }
    var isStreamConnected by remember { mutableStateOf(false) }
    var remoteFrame by remember { mutableStateOf<Bitmap?>(null) }
    var connectionError by remember { mutableStateOf<String?>(null) }

    // Bluetooth pairing states
    val bluetoothAdapter = remember {
        val manager = context.getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager
        manager?.adapter
    }
    var pairedDevices by remember { mutableStateOf(emptyList<BluetoothDevice>()) }
    var selectedDevice by remember { mutableStateOf<BluetoothDevice?>(null) }
    var isDropdownExpanded by remember { mutableStateOf(false) }

    // Fetch paired devices when remote mode is enabled or permissions are granted
    LaunchedEffect(isRemoteMode, hasBluetoothPermission) {
        if (isRemoteMode) {
            pairedDevices = try {
                if (ContextCompat.checkSelfPermission(context, android.Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED || android.os.Build.VERSION.SDK_INT < android.os.Build.VERSION_CODES.S) {
                    bluetoothAdapter?.bondedDevices?.toList() ?: emptyList()
                } else {
                    emptyList()
                }
            } catch (e: SecurityException) {
                emptyList()
            }
        }
    }

    // Bind CameraX preview and analyzer once in LaunchedEffect (triggered when lifecycleOwner or mode changes)
    LaunchedEffect(lifecycleOwner, isRemoteMode) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            cameraProvider.unbindAll()
            
            if (isRemoteMode) {
                cameraControl = null
                return@addListener
            }
            
            // 1. Preview Usecase
            val preview = Preview.Builder().build().apply {
                setSurfaceProvider(previewView.surfaceProvider)
            }

            // 2. Image Analysis Usecase (throttled to keep only the latest frame)
            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            imageAnalysis.setAnalyzer(ContextCompat.getMainExecutor(context)) { imageProxy ->
                val bitmap = try {
                    imageProxy.toBitmap()
                } catch (e: Exception) {
                    null
                }

                if (bitmap != null) {
                    val rotationDegrees = imageProxy.imageInfo.rotationDegrees
                    val rotatedBitmap = if (rotationDegrees != 0) {
                        val matrix = android.graphics.Matrix().apply {
                            postRotate(rotationDegrees.toFloat())
                        }
                        try {
                            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
                        } catch (e: Exception) {
                            bitmap
                        }
                    } else {
                        bitmap
                    }
                    if (!isRemoteMode) {
                        engine.onNewFrame(rotatedBitmap)
                    }
                }
                imageProxy.close()
            }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
            try {
                val camera = cameraProvider.bindToLifecycle(
                    lifecycleOwner,
                    cameraSelector,
                    preview,
                    imageAnalysis
                )
                // Capture the cameraControl handle to trigger focus and exposure updates
                cameraControl = camera.cameraControl
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }, ContextCompat.getMainExecutor(context))
    }

    // Connect to and read RFCOMM Bluetooth stream in background
    LaunchedEffect(selectedDevice, isRemoteMode, isStreamConnected) {
        val dev = selectedDevice
        if (!isRemoteMode || !isStreamConnected || dev == null) {
            remoteFrame = null
            connectionError = null
            return@LaunchedEffect
        }
        
        withContext(Dispatchers.IO) {
            var socket: BluetoothSocket? = null
            var inputStream: java.io.InputStream? = null
            try {
                // SPP UUID (Serial Port Profile)
                val sppUuid = java.util.UUID.fromString("00001101-0000-1000-8000-00805F9B34FB")
                
                // Permission guard
                if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S &&
                    ContextCompat.checkSelfPermission(context, android.Manifest.permission.BLUETOOTH_CONNECT) != PackageManager.PERMISSION_GRANTED) {
                    throw SecurityException("BLUETOOTH_CONNECT permission not granted")
                }
                
                socket = dev.createRfcommSocketToServiceRecord(sppUuid)
                socket.connect()
                
                inputStream = BufferedInputStream(socket.inputStream)
                
                val buffer = ByteArray(1024 * 1024) // 1MB buffer
                var bufferLength = 0
                val readBuffer = ByteArray(4096)
                
                connectionError = null
                
                while (isActive) {
                    val bytesRead = inputStream.read(readBuffer)
                    if (bytesRead == -1) {
                        break
                    }
                    
                    if (bufferLength + bytesRead > buffer.size) {
                        bufferLength = 0 // Overflow protection
                    }
                    System.arraycopy(readBuffer, 0, buffer, bufferLength, bytesRead)
                    bufferLength += bytesRead
                    
                    var i = 0
                    while (i < bufferLength - 1) {
                        if (buffer[i] == 0xFF.toByte() && buffer[i+1] == 0xD8.toByte()) { // SOI
                            var j = i + 2
                            var foundEoi = false
                            while (j < bufferLength - 1) {
                                if (buffer[j] == 0xFF.toByte() && buffer[j+1] == 0xD9.toByte()) { // EOI
                                    foundEoi = true
                                    val jpegLength = j + 2 - i
                                    
                                    try {
                                        val bitmap = BitmapFactory.decodeByteArray(buffer, i, jpegLength)
                                        if (bitmap != null) {
                                            withContext(Dispatchers.Main) {
                                                remoteFrame = bitmap
                                                engine.onNewFrame(bitmap)
                                            }
                                        }
                                    } catch (e: Exception) {
                                        // Ignore corrupt decodings
                                    }
                                    
                                    val remaining = bufferLength - (j + 2)
                                    if (remaining > 0) {
                                        System.arraycopy(buffer, j + 2, buffer, 0, remaining)
                                        bufferLength = remaining
                                    } else {
                                        bufferLength = 0
                                    }
                                    i = -1 // Restart scan
                                    break
                                }
                                j++
                            }
                            if (!foundEoi) {
                                if (i > 0) {
                                    System.arraycopy(buffer, i, buffer, 0, bufferLength - i)
                                    bufferLength -= i
                                }
                                break
                            }
                        }
                        i++
                    }
                }
            } catch (e: Exception) {
                e.printStackTrace()
                withContext(Dispatchers.Main) {
                    connectionError = e.localizedMessage ?: "Bluetooth link failed"
                    isStreamConnected = false
                }
            } finally {
                try {
                    inputStream?.close()
                } catch (e: Exception) {}
                try {
                    socket?.close()
                } catch (e: Exception) {}
            }
        }
    }

    // Automatically apply Auto-Exposure (AE) and Auto-Focus (AF) at the tracked object center coordinate periodically
    LaunchedEffect(engine.isLocked, cameraControl) {
        val ctrl = cameraControl
        if (engine.isLocked && ctrl != null) {
            while (true) {
                if (engine.isWithinFOV) {
                    val bLeft = engine.boxLeft
                    val bTop = engine.boxTop
                    val bRight = engine.boxRight
                    val bBottom = engine.boxBottom
                    val cx = (bLeft + bRight) / 2f
                    val cy = (bTop + bBottom) / 2f

                    if (cx > 0f && cy > 0f && size.width > 0 && size.height > 0) {
                        try {
                            val factory = previewView.meteringPointFactory
                            // Create point for Auto-Exposure (AE) and Auto-Focus (AF) matching center
                            val point = factory.createPoint(cx, cy)
                            val action = FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AE or FocusMeteringAction.FLAG_AF)
                                .disableAutoCancel() // Keep exposure locked at this point
                                .build()
                            ctrl.startFocusAndMetering(action)
                        } catch (e: Exception) {
                            e.printStackTrace()
                        }
                    }
                }
                // Throttled to 350ms to ensure steady hardware changes without register overflows
                delay(350)
            }
        }
    }

    // Holographic infinite animations for UI wow factor
    val infiniteTransition = rememberInfiniteTransition(label = "hologram")
    
    // Animated green radial scanning circle
    val scanRadius by infiniteTransition.animateFloat(
        initialValue = 15f,
        targetValue = 120f,
        animationSpec = infiniteRepeatable(
            animation = tween(1500, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "scanRadius"
    )
    val scanAlpha by infiniteTransition.animateFloat(
        initialValue = 0.8f,
        targetValue = 0.0f,
        animationSpec = infiniteRepeatable(
            animation = tween(1500, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "scanAlpha"
    )

    // Animated chevron arrow scale pulsing for out-of-FOV indicator
    val arrowScale by infiniteTransition.animateFloat(
        initialValue = 0.85f,
        targetValue = 1.15f,
        animationSpec = infiniteRepeatable(
            animation = tween(800, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse
        ),
        label = "arrowScale"
    )

    // Animated green telemetry status dot blinking
    val statusAlpha by infiniteTransition.animateFloat(
        initialValue = 0.3f,
        targetValue = 1.0f,
        animationSpec = infiniteRepeatable(
            animation = tween(1000, easing = EaseInOutSine),
            repeatMode = RepeatMode.Reverse
        ),
        label = "statusAlpha"
    )

    // Check if the current model is loaded in assets
    val isModelLoaded = remember(engine.trackingMode) {
        if (engine.trackingMode == TrackingMode.YOLO) engine.isYoloLoaded else engine.isSamLoaded
    }

    // Dynamic rendering of the glowing neon-green silhouette mask overlay with continuous opacity mapping
    val maskBitmap = remember(engine.lockedMask, engine.maskWidth, engine.maskHeight) {
        val mask = engine.lockedMask
        val w = engine.maskWidth
        val h = engine.maskHeight
        if (mask != null && w > 0 && h > 0 && mask.size == w * h) {
            val pixels = IntArray(w * h)
            for (i in 0 until w * h) {
                val conf = mask[i]
                if (conf > 0.3f) {
                    // Holographic continuous alpha mapping based on confidence
                    val alpha = ((conf - 0.3f) / 0.7f * 110 + 60).toInt().coerceIn(60, 170)
                    pixels[i] = (alpha shl 24) or 0x0000FF66
                } else {
                    pixels[i] = 0x00000000 // Completely transparent
                }
            }
            try {
                Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
            } catch (e: Exception) {
                null
            }
        } else {
            null
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .onGloballyPositioned { coordinates ->
                size = coordinates.size
                engine.updateScreenDimensions(size.width.toFloat(), size.height.toFloat())
            }
    ) {
        if (!isRemoteMode) {
            // 1. Inflate CameraX Preview View safely for local mode
            AndroidView(
                factory = { previewView },
                modifier = Modifier.fillMaxSize(),
                update = {
                    // Empty to avoid re-binding CameraX during UI recompositions!
                }
            )
        }

        // 2. High-Performance Screen Tap Layer and Drawing Canvas
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(isRemoteMode, remoteFrame) {
                    detectTapGestures { offset ->
                        if (size.width > 0 && size.height > 0) {
                            val bitmap = if (isRemoteMode) remoteFrame else previewView.bitmap
                            if (bitmap != null) {
                                engine.lockObject(
                                    offset.x,
                                    offset.y,
                                    size.width.toFloat(),
                                    size.height.toFloat(),
                                    bitmap
                                )
                            }
                        }
                    }
                }
        ) {
            // Draw remote camera stream bitmap if in remote mode
            if (isRemoteMode) {
                remoteFrame?.let { bmp ->
                    try {
                        drawImage(
                            image = bmp.asImageBitmap(),
                            dstSize = IntSize(size.width, size.height)
                        )
                    } catch (e: Exception) {
                        e.printStackTrace()
                    }
                } ?: run {
                    val textPaint = android.graphics.Paint().apply {
                        color = android.graphics.Color.parseColor("#FFFF5500")
                        textSize = 14.dp.toPx()
                        typeface = android.graphics.Typeface.create(android.graphics.Typeface.MONOSPACE, android.graphics.Typeface.BOLD)
                        textAlign = android.graphics.Paint.Align.CENTER
                    }
                    val msg = if (isStreamConnected) {
                        "PAIRING & RECEIVING BT STREAM..."
                    } else {
                        "BLUETOOTH STREAM IDLE. CHOOSE DEVICE & CONNECT."
                    }
                    drawContext.canvas.nativeCanvas.drawText(
                        msg,
                        size.width / 2f,
                        size.height / 2f,
                        textPaint
                    )
                }
            }

            if (engine.isLocked) {
                if (engine.isWithinFOV) {
                    // Draw Locked Target Reticle around the exact tracked object bounding box
                    val bLeft = engine.boxLeft
                    val bTop = engine.boxTop
                    val bRight = engine.boxRight
                    val bBottom = engine.boxBottom
                    
                    val cx = (bLeft + bRight) / 2f
                    val cy = (bTop + bBottom) / 2f
                    
                    // Draw cropped segment mask silhouette overlay
                    maskBitmap?.let { bmp ->
                        try {
                            drawImage(
                                image = bmp.asImageBitmap(),
                                dstOffset = IntOffset(bLeft.toInt(), bTop.toInt()),
                                dstSize = IntSize((bRight - bLeft).toInt().coerceAtLeast(1), (bBottom - bTop).toInt().coerceAtLeast(1))
                            )
                        } catch (e: Exception) {
                            e.printStackTrace()
                        }
                    }

                    val bracketLen = 14.dp.toPx()
                    val strokeWidth = 2.5f.dp.toPx()

                    val targetColor = Color(0xFF00FF66)

                    // Draw dynamic high-tech floating text badge above the top-left corner
                    val label = engine.lockedClassName
                    if (label.isNotEmpty()) {
                        val textPaint = android.graphics.Paint().apply {
                            color = android.graphics.Color.parseColor("#FF00FF66")
                            textSize = 11.dp.toPx()
                            typeface = android.graphics.Typeface.create(android.graphics.Typeface.MONOSPACE, android.graphics.Typeface.BOLD)
                            // High-contrast dropshadow to ensure perfect readability over camera stream
                            setShadowLayer(4f, 2f, 2f, android.graphics.Color.BLACK)
                        }
                        drawContext.canvas.nativeCanvas.drawText(
                            "[$label]",
                            bLeft,
                            bTop - 8.dp.toPx(),
                            textPaint
                        )
                    }

                    // Draw holographic scanning ring centered on target
                    drawCircle(
                        color = targetColor,
                        radius = scanRadius,
                        center = Offset(cx, cy),
                        alpha = scanAlpha,
                        style = Stroke(width = 1.5f.dp.toPx())
                    )

                    // Draw center dot
                    drawCircle(
                        color = targetColor,
                        radius = 4.dp.toPx(),
                        center = Offset(cx, cy)
                    )

                    // Draw outer L-brackets wrapping the exact object bounding box
                    // 1. Top-Left
                    drawLine(
                        color = targetColor,
                        start = Offset(bLeft, bTop),
                        end = Offset(bLeft + bracketLen, bTop),
                        strokeWidth = strokeWidth
                    )
                    drawLine(
                        color = targetColor,
                        start = Offset(bLeft, bTop),
                        end = Offset(bLeft, bTop + bracketLen),
                        strokeWidth = strokeWidth
                    )

                    // 2. Top-Right
                    drawLine(
                        color = targetColor,
                        start = Offset(bRight, bTop),
                        end = Offset(bRight - bracketLen, bTop),
                        strokeWidth = strokeWidth
                    )
                    drawLine(
                        color = targetColor,
                        start = Offset(bRight, bTop),
                        end = Offset(bRight, bTop + bracketLen),
                        strokeWidth = strokeWidth
                    )

                    // 3. Bottom-Left
                    drawLine(
                        color = targetColor,
                        start = Offset(bLeft, bBottom),
                        end = Offset(bLeft + bracketLen, bBottom),
                        strokeWidth = strokeWidth
                    )
                    drawLine(
                        color = targetColor,
                        start = Offset(bLeft, bBottom),
                        end = Offset(bLeft, bBottom - bracketLen),
                        strokeWidth = strokeWidth
                    )

                    // 4. Bottom-Right
                    drawLine(
                        color = targetColor,
                        start = Offset(bRight, bBottom),
                        end = Offset(bRight - bracketLen, bBottom),
                        strokeWidth = strokeWidth
                    )
                    drawLine(
                        color = targetColor,
                        start = Offset(bRight, bBottom),
                        end = Offset(bRight, bBottom - bracketLen),
                        strokeWidth = strokeWidth
                    )
                } else {
                    // Out-of-FOV arrow calculations
                    val padding = 55.dp.toPx()
                    val arrowPos = getEdgeIntercept(
                        size.width.toFloat(),
                        size.height.toFloat(),
                        engine.outOfFovAngle,
                        padding
                    )

                    // Translate and rotate path to face relative target orientation
                    val arrowRadAngle = engine.outOfFovAngle
                    val arrowDegAngle = Math.toDegrees(arrowRadAngle.toDouble()).toFloat()

                    withTransform({
                        translate(arrowPos.x, arrowPos.y)
                        rotate(degrees = arrowDegAngle + 90f, pivot = Offset(0f, 0f))
                        scale(arrowScale, arrowScale, pivot = Offset(0f, 0f))
                    }) {
                        // Drawing path of a sleek neon navigational chevron pointer
                        val path = Path().apply {
                            moveTo(0f, -14.dp.toPx()) // Tip pointing forward (outwards)
                            lineTo(-10.dp.toPx(), 14.dp.toPx()) // Bottom left
                            lineTo(0f, 6.dp.toPx()) // Inward dip
                            lineTo(10.dp.toPx(), 14.dp.toPx()) // Bottom right
                            close()
                        }
                        
                        // Draw chevron with neon pink/orange gradient
                        drawPath(
                            path = path,
                            brush = Brush.verticalGradient(
                                colors = listOf(Color(0xFFFF0055), Color(0xFFFF6600))
                            )
                        )
                    }
                }
            }
        }

        // Prominent Model Missing Warning Banner
        if (!isModelLoaded) {
            Box(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = 96.dp)
                    .background(Color(0xDDFF3B30), shape = RoundedCornerShape(8.dp))
                    .border(1.dp, Color.Red, shape = RoundedCornerShape(8.dp))
                    .padding(horizontal = 16.dp, vertical = 8.dp)
            ) {
                Text(
                    text = "WARNING: ${if (engine.trackingMode == TrackingMode.YOLO) "YOLOv8-seg" else "MobileSAM"} TFLITE MODEL MISSING FROM ASSETS",
                    color = Color.White,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace,
                    textAlign = TextAlign.Center
                )
            }
        }

        // 3. Sci-Fi HUD Telemetry Overlays
        Column(
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(top = 48.dp, start = 16.dp)
                .background(Color(0xAA0B0D17), shape = RoundedCornerShape(12.dp))
                .border(0.5.dp, Color(0x5580859F), shape = RoundedCornerShape(12.dp))
                .padding(12.dp)
                .width(230.dp) // Fixed width for clean column alignments
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                // Blinking target/tracking indicator dot
                val indicatorColor = if (engine.isLocked) {
                    if (engine.isWithinFOV) Color(0xFF00FF66) else Color(0xFFFF5500)
                } else {
                    Color(0xFF80859F)
                }

                Box(
                    modifier = Modifier
                        .size(8.dp)
                        .background(
                            color = indicatorColor.copy(alpha = statusAlpha),
                            shape = RoundedCornerShape(50)
                        )
                )

                Spacer(modifier = Modifier.width(8.dp))

                Text(
                    text = if (engine.isLocked) "TRACKER ACTIVE" else "TRACKER IDLE",
                    style = TextStyle(
                        color = Color.White,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace
                    )
                )
            }

            if (engine.isLocked) {
                Spacer(modifier = Modifier.height(8.dp))

                Text(
                    text = "TARGET: ${engine.lockedClassName}",
                    style = TextStyle(
                        color = Color(0xFF00FF66),
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace
                    )
                )

                Text(
                    text = "FOV STATE: " + if (engine.isWithinFOV) "LOCKED_IN_VIEW" else "OUT_OF_BOUNDS",
                    style = TextStyle(
                        color = if (engine.isWithinFOV) Color(0xFF00FF66) else Color(0xFFFF5500),
                        fontSize = 9.sp,
                        fontFamily = FontFamily.Monospace
                    )
                )

                if (!engine.isWithinFOV) {
                    Text(
                        text = String.format("BEARING: %.1f°", Math.toDegrees(engine.outOfFovAngle.toDouble())),
                        style = TextStyle(
                            color = Color(0xFFFF5500),
                            fontSize = 9.sp,
                            fontFamily = FontFamily.Monospace
                        )
                    )
                }

                Spacer(modifier = Modifier.height(8.dp))
                Spacer(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(0.5.dp)
                        .background(Color(0x3380859F))
                )
                Spacer(modifier = Modifier.height(8.dp))

                Text(
                    text = "--- SPATIAL VECTORS ---",
                    style = TextStyle(
                        color = Color(0xFF00FF66),
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace
                    )
                )

                Spacer(modifier = Modifier.height(4.dp))

                Text(
                    text = String.format("V_cam:  [%.2f, %.2f, %.2f]", engine.telemetryCamX, engine.telemetryCamY, engine.telemetryCamZ),
                    style = TextStyle(
                        color = Color(0xFFA0A5C0),
                        fontSize = 9.sp,
                        fontFamily = FontFamily.Monospace
                    )
                )

                Text(
                    text = String.format("V_world:[%.2f, %.2f, %.2f]", engine.telemetryWorldX, engine.telemetryWorldY, engine.telemetryWorldZ),
                    style = TextStyle(
                        color = Color(0xFFA0A5C0),
                        fontSize = 9.sp,
                        fontFamily = FontFamily.Monospace
                    )
                )

                Text(
                    text = String.format("V_dev:  [%.2f, %.2f, %.2f]", engine.telemetryDeviceX, engine.telemetryDeviceY, engine.telemetryDeviceZ),
                    style = TextStyle(
                        color = Color(0xFFA0A5C0),
                        fontSize = 9.sp,
                        fontFamily = FontFamily.Monospace
                    )
                )
            }

            Spacer(modifier = Modifier.height(8.dp))
            Spacer(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(0.5.dp)
                    .background(Color(0x3380859F))
            )
            Spacer(modifier = Modifier.height(8.dp))

            Text(
                text = "--- DEVICE QUATERNION ---",
                style = TextStyle(
                    color = Color(0xFF00BFFF),
                    fontSize = 9.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace
                )
            )

            Spacer(modifier = Modifier.height(4.dp))

            Text(
                text = String.format("Q_curr [X]: %.4f", engine.telemetryQuatX),
                style = TextStyle(
                    color = Color(0xFFA0A5C0),
                    fontSize = 9.sp,
                    fontFamily = FontFamily.Monospace
                )
            )
            Text(
                text = String.format("Q_curr [Y]: %.4f", engine.telemetryQuatY),
                style = TextStyle(
                    color = Color(0xFFA0A5C0),
                    fontSize = 9.sp,
                    fontFamily = FontFamily.Monospace
                )
            )
            Text(
                text = String.format("Q_curr [Z]: %.4f", engine.telemetryQuatZ),
                style = TextStyle(
                    color = Color(0xFFA0A5C0),
                    fontSize = 9.sp,
                    fontFamily = FontFamily.Monospace
                )
            )
            Text(
                text = String.format("Q_curr [W]: %.4f", engine.telemetryQuatW),
                style = TextStyle(
                    color = Color(0xFFA0A5C0),
                    fontSize = 9.sp,
                    fontFamily = FontFamily.Monospace
                )
            )
        }

        // 4. Interactive Bottom Control Panel (Model selection, Camera Source, and Bluetooth configuration)
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 24.dp)
                .width(320.dp)
                .background(Color(0xEE0B0D17), shape = RoundedCornerShape(16.dp))
                .border(0.5.dp, Color(0x5580859F), shape = RoundedCornerShape(16.dp))
                .padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            // Row 1: Model Selection (YOLO vs SAM)
            Text(
                text = "TRACKING MODEL",
                color = Color(0xFF00BFFF),
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.Monospace,
                modifier = Modifier.padding(bottom = 6.dp)
            )
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(36.dp)
                    .background(Color(0xFF161824), shape = RoundedCornerShape(8.dp))
                    .padding(2.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                val models = listOf(TrackingMode.YOLO to "YOLO-SEG", TrackingMode.SAM to "MOBILE-SAM")
                models.forEach { (mode, label) ->
                    val isSelected = engine.trackingMode == mode
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight()
                            .background(
                                color = if (isSelected) Color(0xFF2E3248) else Color.Transparent,
                                shape = RoundedCornerShape(6.dp)
                            )
                            .clickable {
                                engine.unlock() // Release lock on switch
                                engine.trackingMode = mode
                            },
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = label,
                            color = if (isSelected) Color(0xFF00FF66) else Color(0xFFA0A5C0),
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            fontFamily = FontFamily.Monospace
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(12.dp))

            // Row 2: Camera Source Selection
            Text(
                text = "CAMERA SOURCE",
                color = Color(0xFF00BFFF),
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.Monospace,
                modifier = Modifier.padding(bottom = 6.dp)
            )
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(36.dp)
                    .background(Color(0xFF161824), shape = RoundedCornerShape(8.dp))
                    .padding(2.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                val sources = listOf(false to "LOCAL CAMERA", true to "BLUETOOTH STREAM")
                sources.forEach { (isRemote, label) ->
                    val isSelected = isRemoteMode == isRemote
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight()
                            .background(
                                color = if (isSelected) Color(0xFF2E3248) else Color.Transparent,
                                shape = RoundedCornerShape(6.dp)
                            )
                            .clickable {
                                engine.unlock() // Release lock on switch
                                isRemoteMode = isRemote
                                if (!isRemote) {
                                    isStreamConnected = false
                                }
                            },
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = label,
                            color = if (isSelected) Color(0xFF00FF66) else Color(0xFFA0A5C0),
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            fontFamily = FontFamily.Monospace
                        )
                    }
                }
            }

            // Row 3: Bluetooth pairing configuration if remote stream selected
            if (isRemoteMode) {
                Spacer(modifier = Modifier.height(12.dp))
                if (!hasBluetoothPermission) {
                    Button(
                        onClick = onRequestBluetoothPermission,
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFFF5500)),
                        shape = RoundedCornerShape(8.dp),
                        modifier = Modifier.fillMaxWidth().height(42.dp)
                    ) {
                        Text(
                            text = "GRANT BLUETOOTH CONNECT PERMISSION",
                            color = Color.White,
                            fontSize = 9.sp,
                            fontWeight = FontWeight.Bold,
                            fontFamily = FontFamily.Monospace
                        )
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        // Dropdown selection wrapper
                        Box(
                            modifier = Modifier
                                .weight(1.5f)
                                .height(48.dp)
                                .background(Color(0xFF0F1016), shape = RoundedCornerShape(8.dp))
                                .border(0.5.dp, Color(0xFF2E3248), shape = RoundedCornerShape(8.dp))
                                .clickable { isDropdownExpanded = true }
                                .padding(horizontal = 12.dp),
                            contentAlignment = Alignment.CenterStart
                        ) {
                            val deviceLabel = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S &&
                                ContextCompat.checkSelfPermission(context, android.Manifest.permission.BLUETOOTH_CONNECT) != PackageManager.PERMISSION_GRANTED) {
                                selectedDevice?.address ?: "SELECT BT DEVICE"
                            } else {
                                selectedDevice?.name ?: selectedDevice?.address ?: "SELECT BT DEVICE"
                            }
                            Text(
                                text = deviceLabel,
                                color = Color.White,
                                fontSize = 10.sp,
                                fontFamily = FontFamily.Monospace,
                                maxLines = 1
                            )
                            
                            DropdownMenu(
                                expanded = isDropdownExpanded,
                                onDismissRequest = { isDropdownExpanded = false },
                                modifier = Modifier.background(Color(0xFF161824))
                            ) {
                                pairedDevices.forEach { dev ->
                                    val devName = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S &&
                                        ContextCompat.checkSelfPermission(context, android.Manifest.permission.BLUETOOTH_CONNECT) != PackageManager.PERMISSION_GRANTED) {
                                        dev.address
                                    } else {
                                        dev.name ?: dev.address
                                    }
                                    DropdownMenuItem(
                                        text = {
                                            Text(
                                                text = devName,
                                                color = Color.White,
                                                fontSize = 11.sp,
                                                fontFamily = FontFamily.Monospace
                                            )
                                        },
                                        onClick = {
                                            selectedDevice = dev
                                            isDropdownExpanded = false
                                        }
                                    )
                                }
                                if (pairedDevices.isEmpty()) {
                                    DropdownMenuItem(
                                        text = {
                                            Text(
                                                text = "No paired devices found",
                                                color = Color(0xFFA0A5C0),
                                                fontSize = 10.sp,
                                                fontFamily = FontFamily.Monospace
                                            )
                                        },
                                        onClick = { isDropdownExpanded = false }
                                    )
                                }
                            }
                        }
                        
                        Spacer(modifier = Modifier.width(8.dp))
                        
                        Button(
                            onClick = {
                                if (selectedDevice != null) {
                                    isStreamConnected = !isStreamConnected
                                }
                            },
                            enabled = selectedDevice != null,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = if (isStreamConnected) Color(0xFFFF3B30) else Color(0xFF00FF66),
                                disabledContainerColor = Color(0xFF2E3248)
                            ),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .height(48.dp),
                            contentPadding = PaddingValues(0.dp)
                        ) {
                            Text(
                                text = if (isStreamConnected) "DISCONNECT" else "CONNECT",
                                color = if (selectedDevice != null) Color(0xFF0F1016) else Color(0xFFA0A5C0),
                                fontSize = 9.sp,
                                fontWeight = FontWeight.Bold,
                                fontFamily = FontFamily.Monospace
                            )
                        }
                    }
                }
                
                // Show stream error if any
                connectionError?.let { err ->
                    Spacer(modifier = Modifier.height(4.dp))
                    Text(
                        text = "LINK ERROR: $err",
                        color = Color(0xFFFF3B30),
                        fontSize = 8.sp,
                        fontFamily = FontFamily.Monospace,
                        textAlign = TextAlign.Center
                    )
                }
            }

            // Bottom action: Unlock tracking or display tap instruction
            if (engine.isLocked) {
                Spacer(modifier = Modifier.height(12.dp))
                Button(
                    onClick = { engine.unlock() },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color.Transparent
                    ),
                    shape = RoundedCornerShape(50),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(36.dp)
                        .border(1.dp, Color(0xFFFF3B30), shape = RoundedCornerShape(50))
                ) {
                    Text(
                        text = "RELEASE TRACKING LOCK",
                        color = Color(0xFFFF3B30),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace
                    )
                }
            } else {
                Spacer(modifier = Modifier.height(12.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(36.dp)
                        .background(Color(0xFF161824), shape = RoundedCornerShape(50)),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = "TAP SCREEN TO LOCK TARGET",
                        color = Color(0xFF00FF66),
                        fontSize = 10.sp,
                        fontWeight = FontWeight.SemiBold,
                        fontFamily = FontFamily.Monospace,
                        textAlign = TextAlign.Center
                    )
                }
            }
        }
    }
}

/**
 * Calculates the ray intersection point on an inset screen rectangle bounds.
 */
private fun getEdgeIntercept(width: Float, height: Float, angle: Float, padding: Float): Offset {
    val cx = width / 2.0f
    val cy = height / 2.0f

    // Inset boundary rectangle sizes
    val boundsW = width - 2.0f * padding
    val boundsH = height - 2.0f * padding

    val cosPhi = kotlin.math.cos(angle)
    val sinPhi = kotlin.math.sin(angle)

    var tx = Float.MAX_VALUE
    if (cosPhi > 0f) {
        tx = (boundsW / 2.0f) / cosPhi
    } else if (cosPhi < 0f) {
        tx = (-boundsW / 2.0f) / cosPhi
    }

    var ty = Float.MAX_VALUE
    if (sinPhi > 0f) {
        ty = (boundsH / 2.0f) / sinPhi
    } else if (sinPhi < 0f) {
        ty = (-boundsH / 2.0f) / sinPhi
    }

    val t = kotlin.math.min(tx, ty)

    return Offset(cx + t * cosPhi, cy + t * sinPhi)
}
