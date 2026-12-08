import 'dart:typed_data';

import 'package:file_picker/file_picker.dart';

Future<void> saveReport(String filename, Uint8List bytes) async {
  await FilePicker.platform.saveFile(
    dialogTitle: 'Enregistrer le rapport PDF',
    fileName: filename,
    type: FileType.custom,
    allowedExtensions: ['pdf'],
    bytes: bytes,
  );
}
