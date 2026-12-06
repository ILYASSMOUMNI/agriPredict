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
