package dev.sevin.ctrl.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.RemoteInput
import androidx.core.app.ServiceCompat
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.R
import dev.sevin.ctrl.ui.MainActivity

class CtrlForegroundService : Service() {
    private val refresh = { updateNotification() }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createChannel()
        startAsForeground()
        if (CtrlApp.instance.runtime.settings.chatHeadVisible) {
            CtrlApp.instance.runtime.overlay.show()
        }
        CtrlApp.instance.runtime.addListener(refresh)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> CtrlApp.instance.runtime.agent.stop("stopped: user", "stopped: user")
            ACTION_CONTINUE -> CtrlApp.instance.runtime.agent.continueRun()
            ACTION_PAUSE -> {
                if (CtrlApp.instance.runtime.progress == "Paused") {
                    CtrlApp.instance.runtime.agent.resume()
                } else {
                    CtrlApp.instance.runtime.agent.pause()
                }
            }
            ACTION_REPLY -> {
                val text = RemoteInput.getResultsFromIntent(intent)
                    ?.getCharSequence(KEY_REPLY)
                    ?.toString()
                    .orEmpty()
                if (text.isNotBlank()) CtrlApp.instance.runtime.agent.submit(text)
            }
            ACTION_CONFIRM -> CtrlApp.instance.runtime.agent.resolveConfirm(true)
            ACTION_DENY -> CtrlApp.instance.runtime.agent.resolveConfirm(false)
            ACTION_SHOW_HEAD -> showChatHead()
            ACTION_HIDE_HEAD -> CtrlApp.instance.runtime.overlay.dismissFromUser()
            ACTION_QUIT -> quitFully()
            ACTION_PROMPT_CAPTURE -> promptCaptureConsent()
            ACTION_CAPTURE -> {
                val code = intent.getIntExtra(EXTRA_CODE, 0)
                val data = if (Build.VERSION.SDK_INT >= 33) {
                    intent.getParcelableExtra(EXTRA_DATA, Intent::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    intent.getParcelableExtra(EXTRA_DATA)
                }
                if (data != null && !CtrlApp.instance.runtime.capture.ready) {
                    promoteMediaProjection()
                    CtrlApp.instance.runtime.capture.start(code, data)
                }
                intent.replaceExtras(Bundle())
                intent.action = null
            }
        }
        updateNotification()
        return START_STICKY
    }

    override fun onDestroy() {
        CtrlApp.instance.runtime.removeListener(refresh)
        CtrlApp.instance.runtime.overlay.hide()
        super.onDestroy()
    }

    private fun showChatHead() {
        val runtime = CtrlApp.instance.runtime
        runtime.settings.chatHeadVisible = true
        runtime.overlay.show()
    }

    private fun quitFully() {
        val runtime = CtrlApp.instance.runtime
        if (runtime.agent.running) runtime.agent.stop("stopped: user", "stopped: user")
        runtime.settings.chatHeadVisible = false
        runtime.overlay.hide()
        runtime.capture.stop()
        runtime.log.append("QUIT CTRL")
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun startAsForeground() {
        startForegroundWithTypes(includeProjection = CtrlApp.instance.runtime.capture.ready)
    }

    private fun promoteMediaProjection() {
        startForegroundWithTypes(includeProjection = true)
    }

    private fun startForegroundWithTypes(includeProjection: Boolean) {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= 34) {
            var type = ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
            if (includeProjection) {
                type = type or ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            }
            ServiceCompat.startForeground(this, NOTIF_ID, notification, type)
        } else {
            startForeground(NOTIF_ID, notification)
        }
    }

    private fun updateNotification() {
        val mgr = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        mgr.notify(NOTIF_ID, buildNotification())
    }

    private fun buildNotification(): Notification {
        val runtime = CtrlApp.instance.runtime
        val launch = packageManager.getLaunchIntentForPackage(packageName) ?: Intent(this, MainActivity::class.java)
        val open = PendingIntent.getActivity(
            this, 1, launch,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val stop = PendingIntent.getService(
            this, 2, Intent(this, CtrlForegroundService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val continueRun = PendingIntent.getService(
            this, 10, Intent(this, CtrlForegroundService::class.java).setAction(ACTION_CONTINUE),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val pause = PendingIntent.getService(
            this, 3, Intent(this, CtrlForegroundService::class.java).setAction(ACTION_PAUSE),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val replyIntent = PendingIntent.getService(
            this, 4, Intent(this, CtrlForegroundService::class.java).setAction(ACTION_REPLY),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_MUTABLE,
        )
        val showHead = PendingIntent.getService(
            this, 7, Intent(this, CtrlForegroundService::class.java).setAction(ACTION_SHOW_HEAD),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val quit = PendingIntent.getService(
            this, 8, Intent(this, CtrlForegroundService::class.java).setAction(ACTION_QUIT),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val remote = RemoteInput.Builder(KEY_REPLY).setLabel(getString(R.string.action_reply)).build()
        val replyAction = NotificationCompat.Action.Builder(
            0, getString(R.string.action_reply), replyIntent,
        ).addRemoteInput(remote).build()

        val idle = if (runtime.overlay.showing) {
            getString(R.string.notif_idle)
        } else {
            getString(R.string.notif_head_hidden)
        }
        val builder = NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_ctrl)
            .setContentTitle(getString(R.string.notif_title))
            .setContentText(runtime.progress.takeIf { it.isNotBlank() && it != "Idle" } ?: idle)
            .setContentIntent(open)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .addAction(0, getString(R.string.action_show_head), showHead)
            .addAction(0, getString(R.string.action_quit), quit)
            .addAction(0, getString(R.string.action_stop), stop)
            .addAction(
                0,
                if (runtime.progress == "Paused") getString(R.string.action_resume) else getString(R.string.action_pause),
                pause,
            )
            .addAction(replyAction)
        if (runtime.agent.canContinue || runtime.progress == "Waiting for Continue") {
            builder.addAction(0, getString(R.string.action_continue), continueRun)
        }

        if (runtime.progress == "Waiting for confirm") {
            val confirm = PendingIntent.getService(
                this, 5, Intent(this, CtrlForegroundService::class.java).setAction(ACTION_CONFIRM),
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            )
            val deny = PendingIntent.getService(
                this, 6, Intent(this, CtrlForegroundService::class.java).setAction(ACTION_DENY),
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            )
            builder.addAction(0, getString(R.string.action_confirm), confirm)
            builder.addAction(0, getString(R.string.action_deny), deny)
        }
        return builder.build()
    }

    private fun createChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            val mgr = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
            mgr.createNotificationChannel(
                NotificationChannel(CHANNEL, getString(R.string.channel_control), NotificationManager.IMPORTANCE_LOW),
            )
            mgr.createNotificationChannel(
                NotificationChannel(
                    CHANNEL_CAPTURE,
                    getString(R.string.channel_capture),
                    NotificationManager.IMPORTANCE_HIGH,
                ),
            )
        }
    }

    private fun promptCaptureConsent() {
        val open = PendingIntent.getActivity(
            this,
            9,
            Intent(this, dev.sevin.ctrl.ui.ScreenCaptureActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val notification = NotificationCompat.Builder(this, CHANNEL_CAPTURE)
            .setSmallIcon(R.drawable.ic_ctrl)
            .setContentTitle(getString(R.string.notif_capture_title))
            .setContentText(getString(R.string.notif_capture_text))
            .setContentIntent(open)
            .setAutoCancel(true)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .addAction(0, getString(R.string.action_allow_screenshot), open)
            .build()
        val mgr = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        mgr.notify(CAPTURE_NOTIF_ID, notification)
        try {
            startActivity(
                Intent(this, dev.sevin.ctrl.ui.ScreenCaptureActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            )
        } catch (_: Exception) {
        }
    }

    companion object {
        const val CHANNEL = "ctrl_control"
        const val CHANNEL_CAPTURE = "ctrl_capture"
        const val NOTIF_ID = 41
        const val CAPTURE_NOTIF_ID = 42
        const val KEY_REPLY = "ctrl_reply"
        const val ACTION_STOP = "dev.sevin.ctrl.STOP"
        const val ACTION_CONTINUE = "dev.sevin.ctrl.CONTINUE"
        const val ACTION_PAUSE = "dev.sevin.ctrl.PAUSE"
        const val ACTION_REPLY = "dev.sevin.ctrl.REPLY"
        const val ACTION_CONFIRM = "dev.sevin.ctrl.CONFIRM"
        const val ACTION_DENY = "dev.sevin.ctrl.DENY"
        const val ACTION_CAPTURE = "dev.sevin.ctrl.CAPTURE"
        const val ACTION_SHOW_HEAD = "dev.sevin.ctrl.SHOW_HEAD"
        const val ACTION_HIDE_HEAD = "dev.sevin.ctrl.HIDE_HEAD"
        const val ACTION_QUIT = "dev.sevin.ctrl.QUIT"
        const val ACTION_PROMPT_CAPTURE = "dev.sevin.ctrl.PROMPT_CAPTURE"
        const val EXTRA_CODE = "code"
        const val EXTRA_DATA = "data"

        fun start(context: android.content.Context, action: String? = null) {
            val intent = Intent(context, CtrlForegroundService::class.java)
            if (action != null) intent.action = action
            androidx.core.content.ContextCompat.startForegroundService(context, intent)
        }
    }
}
