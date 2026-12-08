import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

String defaultApiAddress() {
  const configured = String.fromEnvironment('API_BASE_URL');
  if (configured.isNotEmpty) return configured;
  if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) {
    return 'http://10.0.2.2:8000';
  }
  return 'http://127.0.0.1:8000';
}

class ModelStatus {
  const ModelStatus(this.mode, this.name, this.version);

  factory ModelStatus.fromJson(Map<String, dynamic> json) => ModelStatus(
    json['mode'] as String,
    json['name'] as String?,
    json['version'] as String?,
  );

  final String mode;
  final String? name;
  final String? version;
}

class Diagnosis {
  Diagnosis.fromJson(Map<String, dynamic> json)
    : id = json['id'] as String,
      label = json['label'] as String,
      filename = json['filename'] as String,
      plot = json['plot'] as String?,
      date = DateTime.parse(json['created_at'] as String).toLocal(),
      confidence = (json['confidence'] as num?)?.toDouble(),
      uncertain = json['uncertain'] as bool,
      model = ModelStatus.fromJson(json['model'] as Map<String, dynamic>);

  final String id;
  final String label;
  final String filename;
  final String? plot;
  final DateTime date;
  final double? confidence;
  final bool uncertain;
  final ModelStatus model;

  String get statusLabel {
    if (model.mode == 'demo') return 'Simulation';
    return uncertain ? 'Analyse incertaine' : 'Prédiction';
  }
}

class ApiFailure implements Exception {
  const ApiFailure(this.message);
  final String message;
}

class CameraAlert {
  CameraAlert.fromJson(Map<String, dynamic> json)
    : id = json['id'] as String,
      cameraId = json['camera_id'] as String?,
      plot = json['plot'] as String?,
      date = DateTime.parse(json['created_at'] as String).toLocal(),
      label = json['label'] as String,
      model = ModelStatus.fromJson(json['model'] as Map<String, dynamic>),
      read = json['read_at'] != null,
      diagnosisId = json['diagnosis_id'] as String?,
      highPriority = json['priority'] == 'high';

  final String id;
  final String? cameraId;
  final String? plot;
  final DateTime date;
  final String label;
  final ModelStatus model;
  final bool read;
  final String? diagnosisId;
  final bool highPriority;

  String get location => plot ?? cameraId ?? 'Analyse manuelle';

  String get title {
    if (model.mode == 'demo') return 'Simulation · $label';
    return highPriority
        ? 'Suspicion prioritaire · $label'
        : 'Suspicion · $label';
  }
}

class FarmPlot {
  FarmPlot.fromJson(Map<String, dynamic> json)
    : id = json['id'] as String,
      name = json['name'] as String,
      location = json['location'] as String,
      description = json['description'] as String;

  final String id;
  final String name;
  final String location;
  final String description;
}

class AnalysisDetail {
  AnalysisDetail.fromJson(Map<String, dynamic> json)
    : diagnosis = Diagnosis.fromJson(json['diagnosis'] as Map<String, dynamic>),
      status = json['review']['status'] as String,
      note = json['review']['note'] as String,
      hasPhoto = json['has_photo'] as bool;

  final Diagnosis diagnosis;
  final String status;
  final String note;
  final bool hasPhoto;
}

class FarmPlotDetail {
  FarmPlotDetail.fromJson(Map<String, dynamic> json)
    : plot = FarmPlot.fromJson(json['plot'] as Map<String, dynamic>),
      analyses = (json['analyses'] as List<dynamic>)
          .map((row) => AnalysisDetail.fromJson(row as Map<String, dynamic>))
          .toList();

  final FarmPlot plot;
  final List<AnalysisDetail> analyses;
}

class ApiClient {
  ApiClient({String? baseUrl, http.Client? client})
    : _baseUrl = (baseUrl ?? defaultApiAddress()).replaceFirst(
        RegExp(r'/+$'),
        '',
      ),
      _client = client ?? http.Client();

  final String _baseUrl;
  final http.Client _client;
  static const _timeout = Duration(seconds: 30);

  Uri _uri(String route) => Uri.parse('$_baseUrl/api/v1/$route');

  dynamic _read(http.Response response) {
    final dynamic json;
    try {
      json = jsonDecode(utf8.decode(response.bodyBytes));
    } on FormatException {
      throw const ApiFailure('La réponse du serveur est illisible.');
    }
    if (response.statusCode >= 400) {
      final detail = json is Map<String, dynamic> ? json['detail'] : null;
      throw ApiFailure(detail is String ? detail : 'La requête a échoué.');
    }
    return json;
  }

  Future<ModelStatus> model() async => ModelStatus.fromJson(
    _read(await _client.get(_uri('model')).timeout(_timeout))
        as Map<String, dynamic>,
  );

  Future<List<Diagnosis>> history() async {
    final values =
        _read(await _client.get(_uri('diagnoses')).timeout(_timeout))
            as List<dynamic>;
    return values
        .map((row) => Diagnosis.fromJson(row as Map<String, dynamic>))
        .toList();
  }

  Future<List<FarmPlot>> plots() async {
    final rows =
        _read(await _client.get(_uri('plots')).timeout(_timeout))
            as List<dynamic>;
    return rows
        .map((row) => FarmPlot.fromJson(row as Map<String, dynamic>))
        .toList();
  }

  Future<FarmPlotDetail> plotDetail(String id) async => FarmPlotDetail.fromJson(
    _read(await _client.get(_uri('plots/$id')).timeout(_timeout))
        as Map<String, dynamic>,
  );

  Future<FarmPlot> createPlot(
    String name,
    String location,
    String description,
  ) async => FarmPlot.fromJson(
    await _postJson('plots', {
      'name': name,
      'location': location,
      'description': description,
    }),
  );

  Future<AnalysisDetail> analysisDetail(String id) async =>
      AnalysisDetail.fromJson(
        _read(await _client.get(_uri('diagnoses/$id')).timeout(_timeout))
            as Map<String, dynamic>,
      );

  Future<AnalysisDetail> saveReview(
    String id,
    String plot,
    String note,
    String status,
  ) async => AnalysisDetail.fromJson(
    await _postJson('diagnoses/$id/review', {
      'plot': plot.trim().isEmpty ? null : plot.trim(),
      'note': note,
      'status': status,
    }),
  );

  Future<Map<String, dynamic>> _postJson(
    String path,
    Map<String, dynamic> fields,
  ) async =>
      _read(
            await _client
                .post(
                  _uri(path),
                  headers: {'Content-Type': 'application/json'},
                  body: jsonEncode(fields),
                )
                .timeout(_timeout),
          )
          as Map<String, dynamic>;

  Uri photoUri(String id) => _uri('diagnoses/$id/photo');

  Future<Uint8List> report(String id) async {
    final response = await _client
        .get(_uri('diagnoses/$id/report'))
        .timeout(_timeout);
    if (response.statusCode >= 400) _read(response);
    final bytes = response.bodyBytes;
    if (response.statusCode != 200 ||
        bytes.length < 5 ||
        String.fromCharCodes(bytes, 0, 5) != '%PDF-') {
      throw const ApiFailure(
        'Le serveur n’a pas renvoyé un rapport PDF valide.',
      );
    }
    return bytes;
  }

  Future<Uint8List> explanation(String id) async {
    final response = await _client
        .get(_uri('diagnoses/$id/explanation'))
        .timeout(const Duration(seconds: 60));
    if (response.statusCode >= 400) _read(response);
    return response.bodyBytes;
  }

  Future<List<CameraAlert>> alerts() async {
    final values =
        _read(await _client.get(_uri('alerts')).timeout(_timeout))
            as List<dynamic>;
    return values
        .map((row) => CameraAlert.fromJson(row as Map<String, dynamic>))
        .toList();
  }

  Future<CameraAlert> markAlertRead(String id) async => CameraAlert.fromJson(
    _read(await _client.post(_uri('alerts/$id/read')).timeout(_timeout))
        as Map<String, dynamic>,
  );

  Future<Diagnosis> analyze(
    String filename,
    Uint8List bytes,
    String plot,
  ) async {
    final request = http.MultipartRequest('POST', _uri('diagnoses'))
      ..files.add(
        http.MultipartFile.fromBytes('image', bytes, filename: filename),
      );
    if (plot.trim().isNotEmpty) request.fields['plot'] = plot.trim();
    final response = await _client
        .send(request)
        .then(http.Response.fromStream)
        .timeout(_timeout);
    return Diagnosis.fromJson(_read(response) as Map<String, dynamic>);
  }

  void close() => _client.close();
}
