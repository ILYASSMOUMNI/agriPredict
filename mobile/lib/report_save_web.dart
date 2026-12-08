import 'dart:async';
import 'dart:js_interop';
import 'dart:typed_data';

import 'package:web/web.dart' as web;

Future<void> saveReport(String filename, Uint8List bytes) async {
  final blob = web.Blob(
    [bytes.toJS].toJS,
    web.BlobPropertyBag(type: 'application/pdf'),
  );
  final url = web.URL.createObjectURL(blob);
  final link = web.HTMLAnchorElement()
    ..href = url
    ..download = filename;
  link.style.display = 'none';
  try {
    web.document.body!.appendChild(link);
    link.click();
  } finally {
    link.remove();
    Timer(const Duration(seconds: 5), () => web.URL.revokeObjectURL(url));
  }
}
