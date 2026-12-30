package dev.sevin.ctrl.ui

import android.Manifest
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.R
import dev.sevin.ctrl.a11y.CtrlAccessibilityService
import dev.sevin.ctrl.service.CtrlForegroundService

class OnboardingActivity : AppCompatActivity() {
    private val notifyPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { refresh() }

    private val capture = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) {
        // RESULT_CANCELED is a normal skip: capture stays optional and Continue still works.
        refresh()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val rerun = intent?.getBooleanExtra(EXTRA_RERUN, false) == true
        if (CtrlApp.instance.runtime.settings.onboardingDone && !rerun) {
            finish()
            return
        }
        setContentView(R.layout.activity_onboarding)
        findViewById<Button>(R.id.btnOverlay).setOnClickListener {
            startActivity(
                Intent(
                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                    Uri.parse("package:$packageName"),
                ),
            )
        }
        findViewById<Button>(R.id.btnNotify).setOnClickListener {
            if (Build.VERSION.SDK_INT >= 33) {
                notifyPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        findViewById<Button>(R.id.btnAppInfo).setOnClickListener {
            startActivity(
                Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName")),
            )
        }
        findViewById<Button>(R.id.btnA11y).setOnClickListener {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }
        findViewById<Button>(R.id.btnProvider).setOnClickListener {
            startActivity(Intent(this, SettingsActivity::class.java))
        }
        findViewById<Button>(R.id.btnCapture).setOnClickListener {
            if (ScreenCaptureActivity.launching || CtrlApp.instance.runtime.capture.ready) {
                return@setOnClickListener
            }
            ContextCompat.startForegroundService(this, Intent(this, CtrlForegroundService::class.java))
            capture.launch(Intent(this, ScreenCaptureActivity::class.java))
        }
        findViewById<Button>(R.id.btnContinue).apply {
            isEnabled = true
            setOnClickListener {
                CtrlApp.instance.runtime.settings.onboardingDone = true
                finish()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        refresh()
    }

    private fun refresh() {
        val overlay = Settings.canDrawOverlays(this)
        val notify = if (Build.VERSION.SDK_INT >= 33) {
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) ==
                android.content.pm.PackageManager.PERMISSION_GRANTED
        } else true
        val a11y = CtrlAccessibilityService.instance != null || accessibilityEnabled()
        val cap = CtrlApp.instance.runtime.capture.ready
        findViewById<TextView>(R.id.stepOverlay).text = "Overlay: ${if (overlay) "granted" else "needed"}"
        findViewById<TextView>(R.id.stepNotify).text = "Notifications: ${if (notify) "granted" else "needed"}"
        findViewById<TextView>(R.id.stepA11y).text = "Accessibility: ${if (a11y) "enabled" else "needed"}"
        findViewById<TextView>(R.id.stepCapture).text =
            "Screen capture: ${if (cap) "granted" else "optional until a screenshot is needed"}"
        val settings = CtrlApp.instance.runtime.settings
        val provider = settings.selectedProvider
        val ready = when (provider) {
            dev.sevin.ctrl.provider.ProviderId.LOCAL -> settings.ggufUri.isNotBlank()
            dev.sevin.ctrl.provider.ProviderId.WAERHOUSE ->
                settings.currentConfig().baseUrl.isNotBlank()
            else -> settings.apiKey(provider).isNotBlank() && settings.model(provider).isNotBlank()
        }
        findViewById<TextView>(R.id.stepProvider).text =
            "Provider: ${provider.displayName} (${if (ready) "ready" else "needs key or model"})"
    }

    companion object {
        const val EXTRA_RERUN = "rerun_setup"
    }

    private fun accessibilityEnabled(): Boolean {
        val enabled = Settings.Secure.getString(
            contentResolver,
            Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES,
        ).orEmpty()
        return enabled.contains("$packageName/${CtrlAccessibilityService::class.java.name}") ||
            enabled.contains("$packageName/.a11y.CtrlAccessibilityService")
    }
}
