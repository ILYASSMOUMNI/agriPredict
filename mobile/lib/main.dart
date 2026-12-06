import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_localizations/flutter_localizations.dart';
import 'package:image_picker/image_picker.dart';

import 'api.dart';

void main() => runApp(const AgriPredict());

class AgriPredict extends StatelessWidget {
  const AgriPredict({super.key, this.api});
  final ApiClient? api;

  @override
  Widget build(BuildContext context) {
    const background = Color(0xFFF5F6EF);
    return MaterialApp(
      title: 'AgriPredict',
      debugShowCheckedModeBanner: false,
      locale: const Locale('fr'),
      supportedLocales: const [Locale('fr')],
      localizationsDelegates: GlobalMaterialLocalizations.delegates,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF20523C)),
        scaffoldBackgroundColor: background,
        inputDecorationTheme: const InputDecorationTheme(
          border: OutlineInputBorder(),
        ),
        appBarTheme: const AppBarTheme(backgroundColor: background),
      ),
      home: ScanPage(api: api),
    );
  }
}

class ScanPage extends StatefulWidget {
  const ScanPage({super.key, this.api});
  final ApiClient? api;

  @override
  State<ScanPage> createState() => _ScanPageState();
}

class _ScanPageState extends State<ScanPage> {
  final _plot = TextEditingController();
  final _picker = ImagePicker();
  late final _api = widget.api ?? ApiClient();
  ModelStatus? _model;
  List<Diagnosis> _history = [];
  Diagnosis? _result;
  Uint8List? _photo;
  String? _filename;
  String? _error;
  String? _connectionError;
  bool _analyzing = false;
  bool _loading = false;
  int _tab = 0;

  @override
  void initState() {
    super.initState();
    _refresh();
  }

  @override
  void dispose() {
    _plot.dispose();
    if (widget.api == null) _api.close();
    super.dispose();
  }

  Future<void> _refresh() async {
    if (_loading || _analyzing) return;
    setState(() => _loading = true);
    try {
      final model = await _api.model();
      final history = await _api.history();
      if (!mounted) return;
      setState(() {
        _model = model;
        _history = history;
        _connectionError = null;
      });
    } catch (_) {
      if (mounted) {
        setState(() => _connectionError = 'Impossible de joindre l’API.');
      }
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _pickPhoto() async {
    try {
      final file = await _picker.pickImage(source: ImageSource.gallery);
      if (!mounted || file == null) return;
      if (!RegExp(
            r'\.(jpe?g|png|webp)$',
            caseSensitive: false,
          ).hasMatch(file.name) ||
          await file.length() > 8 * 1024 * 1024) {
        if (mounted) {
          setState(
            () => _error =
                'Choisissez une photo JPEG, PNG ou WebP de 8 Mio maximum.',
          );
        }
        return;
      }
      final photo = await file.readAsBytes();
      if (!mounted) return;
      setState(() {
        _photo = photo;
        _filename = file.name;
        _error = null;
        _result = null;
      });
    } catch (_) {
      if (mounted) setState(() => _error = 'Impossible d’ouvrir cette photo.');
    }
  }

  Future<void> _analyze() async {
    final photo = _photo;
    final filename = _filename;
    if (_analyzing || _loading || photo == null || filename == null) return;
    FocusScope.of(context).unfocus();
    setState(() {
      _analyzing = true;
      _error = null;
      _result = null;
    });
    try {
      final diagnosis = await _api.analyze(filename, photo, _plot.text);
      if (!mounted) return;
      setState(() {
        _result = diagnosis;
        _model = diagnosis.model;
        _history = [diagnosis, ..._history].take(30).toList();
        _connectionError = null;
      });
    } on ApiFailure catch (error) {
      if (mounted) setState(() => _error = error.message);
    } catch (_) {
      if (mounted) setState(() => _error = 'Impossible de joindre l’API.');
    } finally {
      if (mounted) setState(() => _analyzing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(
        title: const Row(
          children: [
            Icon(Icons.eco_outlined),
            SizedBox(width: 9),
            Text('AgriPredict'),
          ],
        ),
        actions: [
          IconButton(
            onPressed: _loading || _analyzing ? null : _refresh,
            tooltip: 'Actualiser',
            icon: const Icon(Icons.refresh),
          ),
        ],
      ),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 600),
            child: ListView(
              padding: const EdgeInsets.fromLTRB(18, 14, 18, 30),
              children: [
                if (_loading) const LinearProgressIndicator(),
                if (_connectionError != null) _Notice(_connectionError!),
                if (_tab == 0)
                  ..._scanContent(theme)
                else ...[
                  Text(
                    'Historique des analyses',
                    style: theme.textTheme.headlineMedium,
                  ),
                  const SizedBox(height: 16),
                  if (_history.isEmpty && !_loading)
                    Text(
                      _connectionError == null
                          ? 'Les dernières analyses apparaîtront ici.'
                          : 'Historique indisponible.',
                    ),
                  for (final diagnosis in _history)
                    _ResultCard(
                      diagnosis,
                      key: ValueKey(diagnosis.id),
                      history: true,
                    ),
                ],
              ],
            ),
          ),
        ),
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _tab,
        onDestinationSelected: (index) {
          setState(() => _tab = index);
          if (index == 1) _refresh();
        },
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.center_focus_weak),
            label: 'Analyse',
          ),
          NavigationDestination(icon: Icon(Icons.history), label: 'Historique'),
        ],
      ),
    );
  }

  List<Widget> _scanContent(ThemeData theme) {
    final photo = _photo;
    final result = _result;
    return [
      Text('Analyse foliaire', style: theme.textTheme.headlineMedium),
      const SizedBox(height: 6),
      const Text('Importez une photo de feuille de tomate.'),
      const SizedBox(height: 14),
      if (_model?.mode == 'demo')
        const _Notice('Mode simulation · Résultat d’exemple fixe'),
      if (_model?.mode == 'unavailable')
        const _Notice('Aucun modèle entraîné n’est chargé.'),
      Card(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (photo != null) ...[
                ClipRRect(
                  borderRadius: BorderRadius.circular(12),
                  child: Image.memory(
                    photo,
                    height: 185,
                    fit: BoxFit.contain,
                    semanticLabel: 'Feuille sélectionnée',
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  _filename!,
                  textAlign: TextAlign.center,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                ),
              ],
              OutlinedButton.icon(
                onPressed: _analyzing ? null : _pickPhoto,
                icon: const Icon(Icons.add_photo_alternate_outlined),
                label: Text(
                  photo == null ? 'Choisir une photo' : 'Changer de photo',
                ),
              ),
              const SizedBox(height: 12),
              TextField(
                controller: _plot,
                enabled: !_analyzing,
                maxLength: 100,
                decoration: const InputDecoration(
                  labelText: 'Parcelle (facultatif)',
                  hintText: 'Ex. Serre 2',
                  counterText: '',
                ),
              ),
              if (_error != null)
                Padding(
                  padding: const EdgeInsets.only(top: 10),
                  child: Text(
                    _error!,
                    style: TextStyle(color: theme.colorScheme.error),
                  ),
                ),
              const SizedBox(height: 12),
              FilledButton.icon(
                onPressed:
                    photo == null ||
                        _loading ||
                        _analyzing ||
                        _model?.mode == 'unavailable'
                    ? null
                    : _analyze,
                icon: const Icon(Icons.arrow_forward),
                label: Text(
                  _analyzing ? 'Analyse en cours…' : 'Analyser la photo',
                ),
              ),
            ],
          ),
        ),
      ),
      if (result != null) ...[const SizedBox(height: 12), _ResultCard(result)],
    ];
  }
}

class _ResultCard extends StatelessWidget {
  const _ResultCard(this.diagnosis, {super.key, this.history = false});
  final Diagnosis diagnosis;
  final bool history;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final score = diagnosis.confidence;
    final localization = MaterialLocalizations.of(context);
    final date = localization.formatMediumDate(diagnosis.date);
    final time = localization.formatTimeOfDay(
      TimeOfDay.fromDateTime(diagnosis.date),
    );
    return Card(
      color: theme.colorScheme.secondaryContainer,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(diagnosis.statusLabel, style: theme.textTheme.labelLarge),
            Text(diagnosis.label, style: theme.textTheme.titleLarge),
            if (score != null) ...[
              const SizedBox(height: 8),
              Text('Score du modèle · ${(score * 100).round()} %'),
              LinearProgressIndicator(
                value: score,
                semanticsLabel: 'Score du modèle',
              ),
            ],
            const SizedBox(height: 8),
            Text(
              [
                diagnosis.model.name,
                diagnosis.model.version,
              ].nonNulls.join(' · '),
            ),
            if (diagnosis.plot != null) Text('Parcelle · ${diagnosis.plot}'),
            if (history) Text('${diagnosis.filename} · $date à $time'),
          ],
        ),
      ),
    );
  }
}

class _Notice extends StatelessWidget {
  const _Notice(this.message);
  final String message;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.only(bottom: 10),
    child: Material(
      color: const Color(0xFFF8EED8),
      borderRadius: BorderRadius.circular(10),
      child: Padding(padding: const EdgeInsets.all(12), child: Text(message)),
    ),
  );
}
