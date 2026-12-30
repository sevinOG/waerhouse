package dev.sevin.ctrl.ui

import android.app.Activity
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import dev.sevin.ctrl.service.CtrlForegroundService

class ScreenCaptureActivity : AppCompatActivity() {
    private val launcher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        launching = false
        if (result.resultCode == Activity.RESULT_OK && result.data != null) {
            // Android 14+ consent tokens are single-use. Hand the Intent off once and do not keep it.
            val grant = Intent(result.data)
            val intent = Intent(this, CtrlForegroundService::class.java)
                .setAction(CtrlForegroundService.ACTION_CAPTURE)
                .putExtra(CtrlForegroundService.EXTRA_CODE, result.resultCode)
                .putExtra(CtrlForegroundService.EXTRA_DATA, grant)
            ContextCompat.startForegroundService(this, intent)
            setResult(Activity.RESULT_OK)
        } else {
            setResult(Activity.RESULT_CANCELED)
        }
        finish()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (savedInstanceState != null || launching) {
            return
        }
        launching = true
        val mgr = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        launcher.launch(mgr.createScreenCaptureIntent())
    }

    companion object {
        @Volatile
        var launching: Boolean = false
    }
}
