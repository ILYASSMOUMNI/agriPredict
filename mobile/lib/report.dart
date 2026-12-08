import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:pdfrx/pdfrx.dart';

import 'api.dart';
import 'report_save_native.dart'
    if (dart.library.js_interop) 'report_save_web.dart';

class ReportPage extends StatefulWidget {
  const ReportPage({super.key, required this.id, required this.api});

  final String id;
  final ApiClient api;

  @override
  State<ReportPage> createState() => _ReportPageState();
}

class _ReportPageState extends State<ReportPage> {
  Uint8List? _document;
  String? _error;
  bool _saving = false;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() => _error = null);
    try {
      final bytes = await widget.api.report(widget.id);
      if (mounted) setState(() => _document = bytes);
    } catch (error) {
      if (mounted) {
        setState(() {
          _error = error is ApiFailure
              ? error.message
              : 'Impossible de charger le rapport PDF.';
        });
      }
    }
  }

  Future<void> _save(Uint8List bytes) async {
    setState(() => _saving = true);
    try {
      await saveReport('agripredict-${widget.id.split('-').first}.pdf', bytes);
    } catch (_) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Impossible d’enregistrer le PDF.')),
        );
      }
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  Widget _showReport() {
    if (_document case final bytes?) {
      return PdfViewer.data(
        bytes,
        sourceName: 'agripredict-${widget.id}.pdf',
        params: PdfViewerParams(
          loadingBannerBuilder: (_, _, _) =>
              const Center(child: CircularProgressIndicator()),
          errorBannerBuilder: (_, _, _, _) => const Center(
            child: Text('Le rapport PDF ne peut pas être affiché.'),
          ),
        ),
      );
    }
    final error = _error;
    if (error == null) return const Center(child: CircularProgressIndicator());
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(error, textAlign: TextAlign.center),
            TextButton(onPressed: _load, child: const Text('Réessayer')),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final bytes = _document;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Rapport PDF'),
        actions: [
          IconButton(
            tooltip: 'Enregistrer le PDF',
            onPressed: bytes == null || _saving ? null : () => _save(bytes),
            icon: const Icon(Icons.download_outlined),
          ),
        ],
      ),
      body: SafeArea(child: _showReport()),
    );
  }
}
