import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:url_launcher/url_launcher.dart';

import 'api.dart';

const reviewLabels = {
  'pending': 'À vérifier',
  'monitor': 'À surveiller',
  'resolved': 'Clôturée',
};

String formatScore(double score) {
  if (score < 1 && score >= 0.99995) return '> 99,99 %';
  return '${(score * 100).toStringAsFixed(2).replaceAll('.', ',')} %';
}

String dayLabel(BuildContext context, DateTime day) =>
    MaterialLocalizations.of(context).formatMediumDate(day);

class AnalysisPage extends StatefulWidget {
  const AnalysisPage({super.key, required this.id, required this.api});
  final String id;
  final ApiClient api;

  @override
  State<AnalysisPage> createState() => _AnalysisPageState();
}

class _AnalysisPageState extends State<AnalysisPage> {
  final _plot = TextEditingController();
  final _note = TextEditingController();
  AnalysisDetail? _detail;
  String _status = 'pending';
  String? _error;
  Uint8List? _explanation;
  bool _saving = false;
  bool _explaining = false;

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void dispose() {
    _plot.dispose();
    _note.dispose();
    super.dispose();
  }

  Future<void> _load() async {
    try {
      final detail = await widget.api.analysisDetail(widget.id);
      if (!mounted) return;
      _plot.text = detail.diagnosis.plot ?? '';
      _note.text = detail.note;
      setState(() {
        _detail = detail;
        _status = detail.status;
      });
    } catch (error) {
      _showError(error);
    }
  }

  void _showError(Object error) {
    if (!mounted) return;
    setState(
      () => _error = error is ApiFailure
          ? error.message
          : 'Action indisponible. Réessayez.',
    );
  }

  Future<void> _save() async {
    setState(() {
      _saving = true;
      _error = null;
    });
    try {
      final detail = await widget.api.saveReview(
        widget.id,
        _plot.text,
        _note.text,
        _status,
      );
      if (!mounted) return;
      setState(() => _detail = detail);
      ScaffoldMessenger.of(
        context,
      ).showSnackBar(const SnackBar(content: Text('Suivi enregistré.')));
    } catch (error) {
      _showError(error);
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  Future<void> _explain() async {
    setState(() {
      _explaining = true;
      _error = null;
    });
    try {
      final result = await widget.api.explanation(widget.id);
      if (mounted) setState(() => _explanation = result);
    } catch (error) {
      _showError(error);
    } finally {
      if (mounted) setState(() => _explaining = false);
    }
  }

  Future<void> _download() async {
    try {
      if (!await launchUrl(
        widget.api.reportUri(widget.id),
        mode: LaunchMode.externalApplication,
      )) {
        _showError(const ApiFailure('Impossible d’ouvrir le rapport PDF.'));
      }
    } catch (_) {
      _showError(const ApiFailure('Impossible d’ouvrir le rapport PDF.'));
    }
  }

  @override
  Widget build(BuildContext context) {
    final detail = _detail;
    final image = _explanation;
    return Scaffold(
      appBar: AppBar(title: const Text('Fiche d’analyse')),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 640),
            child: ListView(
              padding: const EdgeInsets.all(18),
              children: [
                if (_error != null)
                  Text(
                    _error!,
                    style: TextStyle(
                      color: Theme.of(context).colorScheme.error,
                    ),
                  ),
                if (detail == null && _error == null)
                  const LinearProgressIndicator(),
                if (detail != null) ...[
                  Text(
                    detail.diagnosis.label,
                    style: Theme.of(context).textTheme.headlineMedium,
                  ),
                  Text(
                    '${detail.diagnosis.statusLabel} · ${dayLabel(context, detail.diagnosis.date)}',
                  ),
                  if (detail.diagnosis.confidence case final score?)
                    Text('Score du modèle · ${formatScore(score)}'),
                  const SizedBox(height: 12),
                  if (detail.hasPhoto) _Photo(id: widget.id, api: widget.api),
                  if (detail.hasPhoto &&
                      detail.diagnosis.model.mode == 'trained' &&
                      image == null)
                    OutlinedButton.icon(
                      onPressed: _explaining ? null : _explain,
                      icon: const Icon(Icons.find_in_page_outlined),
                      label: Text(
                        _explaining
                            ? 'Calcul en cours…'
                            : 'Expliquer la prédiction',
                      ),
                    ),
                  if (image != null) ...[
                    Image.memory(
                      image,
                      height: 205,
                      fit: BoxFit.contain,
                      semanticLabel: 'Carte de sensibilité par masquage',
                    ),
                    const Text(
                      'L’orange indique les zones où le masquage réduit davantage le score.',
                    ),
                  ],
                  const SizedBox(height: 12),
                  TextField(
                    controller: _plot,
                    maxLength: 100,
                    decoration: const InputDecoration(labelText: 'Parcelle'),
                  ),
                  const SizedBox(height: 8),
                  DropdownButtonFormField(
                    initialValue: _status,
                    decoration: const InputDecoration(
                      labelText: 'Statut du suivi',
                    ),
                    items: [
                      for (final entry in reviewLabels.entries)
                        DropdownMenuItem(
                          value: entry.key,
                          child: Text(entry.value),
                        ),
                    ],
                    onChanged: (status) {
                      if (status != null) setState(() => _status = status);
                    },
                  ),
                  const SizedBox(height: 12),
                  TextField(
                    controller: _note,
                    maxLength: 2000,
                    minLines: 2,
                    maxLines: 5,
                    decoration: const InputDecoration(
                      labelText: 'Notes de suivi',
                    ),
                  ),
                  FilledButton(
                    onPressed: _saving ? null : _save,
                    child: const Text('Enregistrer le suivi'),
                  ),
                  OutlinedButton.icon(
                    onPressed: _download,
                    icon: const Icon(Icons.picture_as_pdf_outlined),
                    label: const Text('Télécharger le PDF'),
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class PlotPanel extends StatefulWidget {
  const PlotPanel({super.key, required this.api, required this.openAnalysis});
  final ApiClient api;
  final Future<void> Function(String id) openAnalysis;

  @override
  State<PlotPanel> createState() => _PlotPanelState();
}

class _PlotPanelState extends State<PlotPanel> {
  final _name = TextEditingController();
  final _location = TextEditingController();
  List<FarmPlot> _plots = [];
  FarmPlotDetail? _detail;
  String? _error;
  bool _creating = false;
  bool _saving = false;
  String? _selected;
  final _compare = <String>{};

  @override
  void initState() {
    super.initState();
    _refresh();
  }

  @override
  void dispose() {
    _name.dispose();
    _location.dispose();
    super.dispose();
  }

  void _showError(Object error) {
    if (!mounted) return;
    setState(
      () => _error = error is ApiFailure
          ? error.message
          : 'Parcelles indisponibles.',
    );
  }

  Future<void> _refresh() async {
    try {
      final plots = await widget.api.plots();
      if (mounted) {
        setState(() {
          _plots = plots;
          _error = null;
        });
      }
    } catch (error) {
      _showError(error);
    }
  }

  Future<void> _pick(String id) async {
    if (_selected != id) {
      setState(() {
        _selected = id;
        _detail = null;
        _compare.clear();
      });
    }
    try {
      final detail = await widget.api.plotDetail(id);
      if (!mounted || _selected != id) return;
      setState(() {
        _detail = detail;
        _error = null;
      });
    } catch (error) {
      if (_selected == id) _showError(error);
    }
  }

  Future<void> _create() async {
    if (_name.text.trim().isEmpty) return;
    setState(() {
      _saving = true;
      _error = null;
    });
    try {
      final plot = await widget.api.createPlot(_name.text, _location.text, '');
      if (!mounted) return;
      setState(() {
        _plots = [..._plots, plot];
        _creating = false;
      });
      _name.clear();
      _location.clear();
      await _pick(plot.id);
    } catch (error) {
      _showError(error);
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final detail = _detail;
    final scans = detail?.analyses ?? [];
    final compared = scans
        .where((scan) => _compare.contains(scan.diagnosis.id))
        .toList();
    return ListView(
      padding: const EdgeInsets.all(18),
      children: [
        Text(
          'Suivi des parcelles',
          style: Theme.of(context).textTheme.headlineMedium,
        ),
        const SizedBox(height: 10),
        OutlinedButton.icon(
          onPressed: () => setState(() => _creating = !_creating),
          icon: const Icon(Icons.add),
          label: Text(_creating ? 'Fermer' : 'Nouvelle parcelle'),
        ),
        if (_error != null)
          Text(
            _error!,
            style: TextStyle(color: Theme.of(context).colorScheme.error),
          ),
        if (_creating) ...[
          TextField(
            controller: _name,
            maxLength: 100,
            decoration: const InputDecoration(labelText: 'Nom de la parcelle'),
          ),
          TextField(
            controller: _location,
            maxLength: 160,
            decoration: const InputDecoration(labelText: 'Emplacement'),
          ),
          FilledButton(
            onPressed: _saving ? null : _create,
            child: const Text('Créer la parcelle'),
          ),
        ],
        if (_plots.isNotEmpty)
          Wrap(
            spacing: 7,
            children: [
              for (final plot in _plots)
                ChoiceChip(
                  label: Text(plot.name),
                  selected: _selected == plot.id,
                  onSelected: (_) => _pick(plot.id),
                ),
            ],
          ),
        if (detail != null) ...[
          const SizedBox(height: 14),
          Text(detail.plot.name, style: Theme.of(context).textTheme.titleLarge),
          if (detail.plot.location.isNotEmpty) Text(detail.plot.location),
          if (scans.isEmpty)
            const Text(
              'Associez une analyse à cette parcelle depuis sa fiche.',
            ),
          if (scans.isNotEmpty)
            const Text('Cochez deux observations pour les comparer.'),
          for (final scan in scans)
            ListTile(
              contentPadding: EdgeInsets.zero,
              leading: Checkbox(
                semanticLabel: 'Comparer ${scan.diagnosis.filename}',
                value: _compare.contains(scan.diagnosis.id),
                onChanged:
                    _compare.length >= 2 &&
                        !_compare.contains(scan.diagnosis.id)
                    ? null
                    : (checked) => setState(() {
                        if (checked == true) {
                          _compare.add(scan.diagnosis.id);
                        } else {
                          _compare.remove(scan.diagnosis.id);
                        }
                      }),
              ),
              title: Text(scan.diagnosis.label),
              subtitle: Text(
                '${dayLabel(context, scan.diagnosis.date)} · ${reviewLabels[scan.status]}',
              ),
              trailing: const Icon(Icons.chevron_right),
              onTap: () async {
                await widget.openAnalysis(scan.diagnosis.id);
                if (mounted) await _pick(detail.plot.id);
              },
            ),
          if (compared.length == 2) ...[
            Text(
              'Comparaison des observations',
              style: Theme.of(context).textTheme.titleLarge,
            ),
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                for (final scan in compared.reversed)
                  Expanded(
                    child: Card(
                      child: Padding(
                        padding: const EdgeInsets.all(8),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            if (scan.hasPhoto)
                              _Photo(
                                id: scan.diagnosis.id,
                                api: widget.api,
                                height: 120,
                              )
                            else
                              const Text('Photo indisponible'),
                            Text(dayLabel(context, scan.diagnosis.date)),
                            Text(scan.diagnosis.label),
                            if (scan.note.isNotEmpty) Text(scan.note),
                          ],
                        ),
                      ),
                    ),
                  ),
              ],
            ),
          ],
        ],
      ],
    );
  }
}

class _Photo extends StatelessWidget {
  const _Photo({required this.id, required this.api, this.height = 205});
  final String id;
  final ApiClient api;
  final double height;

  @override
  Widget build(BuildContext context) => Image.network(
    api.photoUri(id).toString(),
    height: height,
    width: double.infinity,
    fit: BoxFit.contain,
    semanticLabel: 'Photo analysée',
    errorBuilder: (_, _, _) => const Text('Photo indisponible'),
  );
}
