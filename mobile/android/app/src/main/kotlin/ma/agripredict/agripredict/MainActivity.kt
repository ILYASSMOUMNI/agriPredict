package ma.agripredict.agripredict

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    private val channelId = "urgent_leaf_diagnosis"
    private val permissionRequest = 4101
    private var permissionResult: MethodChannel.Result? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "agripredict/notifications")
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "requestPermission" -> enableNotifications(result)
                    "show" -> {
                        val id = call.argument<String>("id")
                        val message = call.argument<String>("message")
                        if (id == null || message == null) {
                            result.error("bad_arguments", "Notification incomplète.", null)
                        } else {
                            result.success(showNotification(id, message))
                        }
                    }
                    else -> result.notImplemented()
                }
            }
    }

    private fun manager() = getSystemService(NotificationManager::class.java)

    private fun ensureChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            manager().createNotificationChannel(
                NotificationChannel(channelId, "Suspicion importante sur tomate", NotificationManager.IMPORTANCE_HIGH)
            )
        }
    }

    private fun canNotify() =
        (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED) &&
            manager().areNotificationsEnabled() &&
            (Build.VERSION.SDK_INT < Build.VERSION_CODES.O ||
                manager().getNotificationChannel(channelId)?.importance != NotificationManager.IMPORTANCE_NONE)

    private fun enableNotifications(result: MethodChannel.Result) {
        ensureChannel()
        if (permissionResult != null) {
            result.success(false)
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            permissionResult = result
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), permissionRequest)
        } else {
            result.success(canNotify())
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<out String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == permissionRequest) {
            permissionResult?.success(canNotify())
            permissionResult = null
        }
    }

    @Suppress("DEPRECATION")
    private fun showNotification(id: String, message: String): Boolean {
        ensureChannel()
        if (!canNotify()) return false
        val launchIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
        }
        val action = PendingIntent.getActivity(this, 0, launchIntent, PendingIntent.FLAG_IMMUTABLE)
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, channelId)
        } else {
            Notification.Builder(this).setPriority(Notification.PRIORITY_HIGH).setDefaults(Notification.DEFAULT_ALL)
        }
        manager().notify(id.hashCode(), builder
            .setSmallIcon(android.R.drawable.stat_notify_error)
            .setContentTitle("AgriPredict · Alerte prioritaire")
            .setContentText(message)
            .setStyle(Notification.BigTextStyle().bigText(message))
            .setAutoCancel(true)
            .setContentIntent(action)
            .build())
        return true
    }
}
