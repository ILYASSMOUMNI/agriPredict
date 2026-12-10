import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/foundation.dart'
    show TargetPlatform, defaultTargetPlatform, kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_localizations/flutter_localizations.dart';
import 'package:image_picker/image_picker.dart';

import 'api.dart';
import 'followup.dart';
import 'notifications.dart';
import 'server_settings.dart';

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
      home:
          !kIsWeb && defaultTargetPlatform == TargetPlatform.iOS && api == null
          ? ServerSettings(
              builder: (address, edit) => ScanPage(
                key: ValueKey(address),
                baseUrl: address,
                editServer: edit,
              ),
            )
          : ScanPage(api: api),
    );
  }
}

class ScanPage extends StatefulWidget {
  const ScanPage({super.key, this.api, this.baseUrl, this.editServer});
  final ApiClient? api;
  final String? baseUrl;
  final VoidCallback? editServer;

  @override
  State<ScanPage> createState() => _ScanPageState();
}

class _ScanPageState extends State<ScanPage> with WidgetsBindingObserver {
  final _plot = TextEditingController();
  final _picker = ImagePicker();
  late final _api = widget.api ?? ApiClient(baseUrl: widget.baseUrl);
  ModelStatus? _model;
  List<Diagnosis> _history = [];
  List<CameraAlert> _alerts = [];
  Timer? _alertPoll;
  bool _loadingAlerts = false;
  bool _loadedAlerts = false;
  String? _alertsError;
  String? _notificationStatus;
  final _markingAlerts = <String>{};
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
    WidgetsBinding.instance.addObserver(this);
    _refresh();
    _startAlertPoll();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _alertPoll?.cancel();
    _plot.dispose();
    if (widget.api == null) _api.close();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      _startAlertPoll();
    } else {
      _alertPoll?.cancel();
    }
  }

  void _startAlertPoll() {
    _alertPoll?.cancel();
    unawaited(_refreshAlerts());
    _alertPoll = Timer.periodic(const Duration(seconds: 8), (_) {
      unawaited(_refreshAlerts());
    });
  }

  Future<void> _refreshAlerts() async {
    if (_loadingAlerts) return;
    _loadingAlerts = true;
    try {
      final incoming = await _api.alerts();
      if (!mounted) return;
      final previouslySeen = _alerts.map((alert) => alert.id).toSet();
      final latest = incoming.where(
        (alert) => !alert.read && !previouslySeen.contains(alert.id),
      );
      if (_loadedAlerts && latest.isNotEmpty) {
        for (final alert in latest) {
          unawaited(MobileNotifications.show(alert));
        }
        final alert = latest.first;
        final messenger = ScaffoldMessenger.of(context);
        messenger.hideCurrentSnackBar();
        messenger.showSnackBar(
          SnackBar(
            content: Text(alert.title),
            action: SnackBarAction(
              label: 'Voir',
              onPressed: () {
                setState(() => _tab = 2);
                final id = alert.diagnosisId;
                if (id != null) unawaited(_openAnalysis(id));
              },
            ),
          ),
        );
      }
      setState(() {
        final alreadyRead = {
          for (final alert in _alerts)
            if (alert.read) alert.id: alert,
        };
        _alerts = [
          for (final alert in incoming) alreadyRead[alert.id] ?? alert,
        ];
        _alertsError = null;
        _loadedAlerts = true;
      });
    } catch (_) {
      if (mounted) {
        setState(() => _alertsError = 'Alertes indisponibles. Réessayez.');
      }
    } finally {
      _loadingAlerts = false;
    }
  }

  Future<void> _markAlertRead(CameraAlert alert) async {
    if (_markingAlerts.contains(alert.id)) return;
    setState(() => _markingAlerts.add(alert.id));
    try {
      final updated = await _api.markAlertRead(alert.id);
      if (!mounted) return;
      setState(() {
        _alerts = [
          for (final current in _alerts)
            if (current.id == updated.id) updated else current,
        ];
        _alertsError = null;
      });
    } catch (_) {
      if (mounted) {
        setState(
          () => _alertsError = 'Impossible de marquer cette alerte comme lue.',
        );
      }
    } finally {
      if (mounted) setState(() => _markingAlerts.remove(alert.id));
    }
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
      unawaited(_refreshAlerts());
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
    final unread = _alerts.where((alert) => !alert.read).length;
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
          if (widget.editServer != null)
            IconButton(
              onPressed: _analyzing ? null : widget.editServer,
              tooltip: 'Adresse du serveur',
              icon: const Icon(Icons.settings_outlined),
            ),
          if (_tab != 3)
            IconButton(
              onPressed: _tab == 2
                  ? _refreshAlerts
                  : _loading || _analyzing
                  ? null
                  : _refresh,
              tooltip: 'Actualiser',
              icon: const Icon(Icons.refresh),
            ),
        ],
      ),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 600),
            child: _tab == 3
                ? PlotPanel(api: _api, openAnalysis: _openAnalysis)
                : ListView(
                    padding: const EdgeInsets.fromLTRB(18, 14, 18, 30),
                    children: [
                      if (_loading) const LinearProgressIndicator(),
                      if (_connectionError != null) _Notice(_connectionError!),
                      if (_tab == 0)
                        ..._scanContent(theme)
                      else if (_tab == 2)
                        ..._alertContent(context)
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
                            openAnalysis: () => _openAnalysis(diagnosis.id),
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
          if (index == 2) _refreshAlerts();
        },
        destinations: [
          const NavigationDestination(
            icon: Icon(Icons.center_focus_weak),
            label: 'Analyse',
          ),
          const NavigationDestination(
            icon: Icon(Icons.history),
            label: 'Historique',
          ),
          NavigationDestination(
            icon: Badge.count(
              count: unread,
              isLabelVisible: unread > 0,
              child: const Icon(Icons.notifications_outlined),
            ),
            label: 'Alertes',
          ),
          const NavigationDestination(
            icon: Icon(Icons.location_on_outlined),
            label: 'Parcelles',
          ),
        ],
      ),
    );
  }

  Future<void> _openAnalysis(String id) async {
    await Navigator.of(context).push<void>(
      MaterialPageRoute(
        builder: (_) => AnalysisPage(id: id, api: _api),
      ),
    );
    if (mounted) await _refresh();
  }

  Future<void> _enableNotifications() async {
    bool enabled;
    try {
      enabled = await MobileNotifications.requestPermission();
    } catch (_) {
      enabled = false;
    }
    if (!mounted) return;
    setState(
      () => _notificationStatus = enabled
          ? 'Notifications Android activées.'
          : 'Autorisez les notifications dans les réglages Android.',
    );
  }

  List<Widget> _alertContent(BuildContext context) {
    final localization = MaterialLocalizations.of(context);
    return [
      Text('Alertes', style: Theme.of(context).textTheme.headlineMedium),
      const SizedBox(height: 12),
      if (MobileNotifications.available)
        OutlinedButton(
          onPressed: _enableNotifications,
          child: const Text('Activer les notifications Android'),
        ),
      if (_notificationStatus != null) Text(_notificationStatus!),
      if (_alertsError != null) _Notice(_alertsError!),
      if (_alerts.isEmpty && _alertsError == null)
        Text(
          _loadedAlerts
              ? 'Aucune alerte pour le moment.'
              : 'Chargement des alertes…',
        ),
      for (final alert in _alerts)
        Card(
          key: ValueKey(alert.id),
          child: ListTile(
            leading: Icon(
              alert.read
                  ? Icons.notifications_none
                  : Icons.notifications_active_outlined,
            ),
            title: Text(alert.title),
            subtitle: Text(
              '${alert.location}\n'
              '${localization.formatMediumDate(alert.date)} · '
              '${localization.formatTimeOfDay(TimeOfDay.fromDateTime(alert.date))}',
            ),
            isThreeLine: true,
            onTap: alert.diagnosisId == null
                ? null
                : () => _openAnalysis(alert.diagnosisId!),
            trailing: alert.read
                ? null
                : IconButton(
                    tooltip: 'Marquer comme lue',
                    onPressed: _markingAlerts.contains(alert.id)
                        ? null
                        : () => _markAlertRead(alert),
                    icon: const Icon(Icons.done),
                  ),
          ),
        ),
    ];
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
      if (result != null) ...[
        const SizedBox(height: 12),
        _ResultCard(result, openAnalysis: () => _openAnalysis(result.id)),
      ],
    ];
  }
}

class _ResultCard extends StatelessWidget {
  const _ResultCard(
    this.diagnosis, {
    super.key,
    this.history = false,
    required this.openAnalysis,
  });
  final Diagnosis diagnosis;
  final bool history;
  final VoidCallback openAnalysis;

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
              Text('Score du modèle · ${formatScore(score)}'),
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
            TextButton.icon(
              onPressed: openAnalysis,
              icon: const Icon(Icons.arrow_forward),
              label: const Text('Ouvrir la fiche de suivi'),
            ),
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
