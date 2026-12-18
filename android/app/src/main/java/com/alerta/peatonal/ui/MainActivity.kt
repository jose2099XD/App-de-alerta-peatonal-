package com.alerta.peatonal.ui

import android.app.ActivityManager
import android.os.Bundle
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.alerta.peatonal.R
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import java.io.FileNotFoundException

/**
 * Fase 0 (Gate 0): Verifica carga del modelo .tflite desde assets sin copiar al Java Heap
 * y mide una inferencia en vacío en CPU XNNPACK.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var tvStatus: TextView
    private lateinit var btnRunDummy: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvStatus = findViewById(R.id.tvStatus)
        btnRunDummy = findViewById(R.id.btnRunDummy)

        btnRunDummy.setOnClickListener {
            runGate0Check()
        }

        runGate0Check()
    }

    private fun runGate0Check() {
        val modelAsset = resolveModelAsset()
        if (modelAsset == null) {
            val msg = buildString {
                appendLine("FALTA MODELO EN ASSETS")
                appendLine("1. Ejecuta ml/notebooks/mock_export_colab.ipynb en Google Colab.")
                appendLine("2. Copia mock_320_int8.tflite a android/app/src/main/assets/")
                appendLine("3. Recompila y presiona el botón.")
            }
            tvStatus.text = msg
            Log.w(TAG, msg)
            return
        }

        var compiledModel: CompiledModel? = null
        try {
            // Verificar que el .tflite no está comprimido en el APK (noCompress += "tflite")
            val afd = assets.openFd(modelAsset)
            val modelBytes = afd.length
            afd.close()

            val tLoadStart = SystemClock.elapsedRealtimeNanos()
            val options = CompiledModel.Options(Accelerator.CPU)
            compiledModel = CompiledModel.create(assets, modelAsset, options)
            val loadMs = (SystemClock.elapsedRealtimeNanos() - tLoadStart) / 1_000_000.0

            val inputBuffers = compiledModel.createInputBuffers()
            val outputBuffers = compiledModel.createOutputBuffers()

            // Tensor estático [1, 320, 320, 3] en vacío para verificación de Gate 0
            val dummyInput = FloatArray(INPUT_SIZE * INPUT_SIZE * 3)
            inputBuffers[0].writeFloat(dummyInput)

            val tInferStart = SystemClock.elapsedRealtimeNanos()
            compiledModel.run(inputBuffers, outputBuffers)
            val inferMs = (SystemClock.elapsedRealtimeNanos() - tInferStart) / 1_000_000.0

            val outFloats = outputBuffers[0].readFloat()
            inputBuffers.forEach { it.close() }
            outputBuffers.forEach { it.close() }

            val memInfo = ActivityManager.MemoryInfo()
            (getSystemService(ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(memInfo)
            val pssMb = Debug.getPss() / 1024.0

            val report = buildString {
                appendLine("GATE 0 OK")
                appendLine("Modelo: $modelAsset (${"%.2f".format(modelBytes / (1024.0 * 1024.0))} MB)")
                appendLine("Carga mmap LiteRT CPU: ${"%.1f".format(loadMs)} ms")
                appendLine("Inferencia en vacío: ${"%.1f".format(inferMs)} ms")
                appendLine("Salida floats: ${outFloats.size}")
                appendLine("PSS proceso: ${"%.1f".format(pssMb)} MB")
                appendLine("RAM disp. sistema: ${memInfo.availMem / (1024 * 1024)} / ${memInfo.totalMem / (1024 * 1024)} MB")
            }

            tvStatus.text = report
            Log.i(TAG, report)
        } catch (e: FileNotFoundException) {
            val err = "Asset no encontrado o comprimido en APK (revisar noCompress): ${e.message}"
            tvStatus.text = err
            Log.e(TAG, err, e)
        } catch (e: Exception) {
            val err = "Error ejecutando Gate 0: ${e.javaClass.simpleName}: ${e.message}"
            tvStatus.text = err
            Log.e(TAG, err, e)
        } finally {
            compiledModel?.close()
        }
    }

    private fun resolveModelAsset(): String? {
        val list = assets.list("") ?: return null
        return when {
            list.contains(MOCK_MODEL) -> MOCK_MODEL
            list.contains(PROD_MODEL) -> PROD_MODEL
            else -> null
        }
    }

    companion object {
        private const val TAG = "Gate0"
        private const val INPUT_SIZE = 320
        private const val MOCK_MODEL = "mock_320_int8.tflite"
        private const val PROD_MODEL = "detector_320_int8.tflite"
    }
}
