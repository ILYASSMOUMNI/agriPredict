import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';

class ServerSettings extends StatefulWidget {
  const ServerSettings({super.key, required this.builder});

  final Widget Function(String address, VoidCallback edit) builder;

  @override
  State<ServerSettings> createState() => _ServerSettingsState();
}

class _ServerSettingsState extends State<ServerSettings> {
  static const _key = 'api_server_url';
  late final _preferences = SharedPreferencesAsync();
  String? _address;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    String? saved;
    try {
      saved = await _preferences.getString(_key);
    } catch (_) {
      // The compiled default is still available if settings cannot be read.
    }
    const configured = String.fromEnvironment('API_BASE_URL');
    if (mounted) setState(() => _address = saved ?? configured);
  }

  Future<void> _edit() async {
    final address = await showDialog<String>(
      context: context,
      builder: (_) => _ServerDialog(address: _address ?? ''),
    );
    if (!mounted || address == null || address == _address) return;
    try {
      await _preferences.setString(_key, address);
    } catch (_) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Cette adresse sera utilisée pour cette session.'),
          ),
        );
      }
    }
    if (mounted) setState(() => _address = address);
  }

  @override
  Widget build(BuildContext context) {
    final address = _address;
    if (address == null) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }
    if (address.isNotEmpty) return widget.builder(address, _edit);
    return Scaffold(
      appBar: AppBar(title: const Text('AgriPredict')),
      body: Center(
        child: FilledButton(
          onPressed: _edit,
          child: const Text('Configurer le serveur'),
        ),
      ),
    );
  }
}

class _ServerDialog extends StatefulWidget {
  const _ServerDialog({required this.address});

  final String address;

  @override
  State<_ServerDialog> createState() => _ServerDialogState();
}

class _ServerDialogState extends State<_ServerDialog> {
  late final _controller = TextEditingController(text: widget.address);
  final _form = GlobalKey<FormState>();

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  String? _validate(String? value) {
    final url = Uri.tryParse(value?.trim() ?? '');
    if (url == null ||
        (url.scheme != 'http' && url.scheme != 'https') ||
        url.host.isEmpty ||
        url.userInfo.isNotEmpty ||
        url.hasQuery ||
        url.hasFragment) {
      return 'Saisissez une adresse HTTP ou HTTPS valide.';
    }
    return null;
  }

  void _save() {
    if (_form.currentState!.validate()) {
      Navigator.pop(context, _controller.text.trim());
    }
  }

  @override
  Widget build(BuildContext context) => AlertDialog(
    title: const Text('Adresse du serveur'),
    content: Form(
      key: _form,
      child: TextFormField(
        controller: _controller,
        autofocus: true,
        keyboardType: TextInputType.url,
        autocorrect: false,
        decoration: const InputDecoration(hintText: 'http://192.168.1.20:8082'),
        validator: _validate,
        onFieldSubmitted: (_) => _save(),
      ),
    ),
    actions: [
      TextButton(
        onPressed: () => Navigator.pop(context),
        child: const Text('Annuler'),
      ),
      FilledButton(onPressed: _save, child: const Text('Enregistrer')),
    ],
  );
}
