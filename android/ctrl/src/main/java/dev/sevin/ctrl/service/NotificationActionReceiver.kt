package dev.sevin.ctrl.service

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent

/** Reserved for future notification broadcast actions. v0.1 routes actions through the service. */
class NotificationActionReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) = Unit
}
