package com.gramintriage.app

import android.app.AlarmManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.Build
import androidx.core.app.NotificationCompat

class FollowUpReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val patientId = intent.getStringExtra("patient_id") ?: "Patient"
        val patientName = intent.getStringExtra("patient_name") ?: "Home-Care Patient"
        val village = intent.getStringExtra("village") ?: "Village"
        val triageLevel = intent.getStringExtra("triage_level") ?: "SELF_CARE"
        val hours = intent.getIntExtra("due_hours", 48)
        val notifId = (intent.getStringExtra("followup_id") ?: patientId).hashCode()

        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channelId = "asha_followup_channel"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                channelId,
                "ASHA Home-Care Follow-Up Reminders",
                NotificationManager.IMPORTANCE_HIGH
            ).apply {
                description = "Offline reminders for ASHA workers to revisit home-care patients after 48-72 hours."
            }
            nm.createNotificationChannel(ch)
        }

        val openIntent = Intent(context, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val pi = PendingIntent.getActivity(
            context, notifId, openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val title = "🔔 ASHA Follow-Up Visit Due: $patientName"
        val body = "$hours-hour checkup ($triageLevel) • $patientId, $village. Re-check Temp, SpO2 & symptoms; escalate to PHC if worse."
        val notif = NotificationCompat.Builder(context, channelId)
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle(title)
            .setContentText(body)
            .setStyle(NotificationCompat.BigTextStyle().bigText(body))
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setAutoCancel(true)
            .setContentIntent(pi)
            .build()

        nm.notify(notifId, notif)
    }
}

object FollowUpScheduler {
    fun scheduleReminder(
        context: Context,
        followupId: String,
        patientId: String,
        patientName: String,
        village: String,
        triageLevel: String,
        dueHours: Int,
        delayMs: Long
    ) {
        val am = context.getSystemService(Context.ALARM_SERVICE) as? AlarmManager ?: return
        val intent = Intent(context, FollowUpReceiver::class.java).apply {
            putExtra("followup_id", followupId)
            putExtra("patient_id", patientId)
            putExtra("patient_name", patientName)
            putExtra("village", village)
            putExtra("triage_level", triageLevel)
            putExtra("due_hours", dueHours)
        }
        val reqCode = followupId.hashCode()
        val pi = PendingIntent.getBroadcast(
            context, reqCode, intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val triggerAt = System.currentTimeMillis() + delayMs
        am.set(AlarmManager.RTC_WAKEUP, triggerAt, pi)
    }
}
