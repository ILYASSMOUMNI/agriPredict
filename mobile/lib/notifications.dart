import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'api.dart';

class MobileNotifications {
  static const _channel = MethodChannel('agripredict/notifications');

  static bool get available =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  static Future<bool> requestPermission() async {
    return await _channel.invokeMethod<bool>('requestPermission') ?? false;
  }

  static Future<void> show(CameraAlert alert) async {
    if (!available || !alert.highPriority || alert.model.mode != 'trained') {
      return;
    }
    try {
      await _channel.invokeMethod<bool>('show', {
        'id': alert.id,
        'message': '${alert.label} · ${alert.location}. Examinez la feuille.',
      });
    } on PlatformException {
      // The alert remains in the in-app inbox if Android rejects delivery.
    } on MissingPluginException {
      // Older Android builds can still use the in-app inbox.
    }
  }
}
