import 'package:agripredict/api.dart';
import 'package:agripredict/main.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  testWidgets('affiche le mode simulation et ouvre l’historique', (
    tester,
  ) async {
    final api = ApiClient(
      client: MockClient((request) async {
        final body = request.url.path.endsWith('/model')
            ? '{"mode":"demo","name":"Simulation","version":"demo-v1"}'
            : '[]';
        return http.Response(body, 200);
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(AgriPredict(api: api));
    await tester.pumpAndSettle();
    expect(find.text('Analyse foliaire'), findsOneWidget);
    expect(
      find.text('Mode simulation · Résultat d’exemple fixe'),
      findsOneWidget,
    );
    final analyzeButton = tester.widget<FilledButton>(
      find.widgetWithText(FilledButton, 'Analyser la photo'),
    );
    expect(analyzeButton.onPressed, isNull);
    await tester.tap(find.text('Historique'));
    await tester.pumpAndSettle();
    expect(find.text('Historique des analyses'), findsOneWidget);
    await tester.pumpWidget(const SizedBox());
  });

  testWidgets('affiche puis marque comme lue une alerte de caméra', (
    tester,
  ) async {
    const event =
        '{"id":"abc","camera_id":"serre-2","created_at":"2026-12-06T09:00:00Z",'
        '"plot":"Serre 2","label":"Alternariose","model":{"mode":"demo","name":"Simulation","version":"demo-v1"},';
    var sent = false;
    final api = ApiClient(
      client: MockClient((request) async {
        if (request.method == 'POST' &&
            request.url.path.endsWith('/alerts/abc/read')) {
          sent = true;
          return http.Response('$event"read_at":"2026-12-06T09:01:00Z"}', 200);
        }
        if (request.url.path.endsWith('/alerts')) {
          return http.Response('[$event"read_at":null}]', 200);
        }
        if (request.url.path.endsWith('/model')) {
          return http.Response(
            '{"mode":"demo","name":"Simulation","version":"demo-v1"}',
            200,
          );
        }
        return http.Response('[]', 200);
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(AgriPredict(api: api));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Alertes'));
    await tester.pumpAndSettle();
    expect(find.text('Simulation · Alternariose'), findsOneWidget);
    await tester.tap(find.byTooltip('Marquer comme lue'));
    await tester.pumpAndSettle();
    expect(sent, isTrue);
    expect(find.byTooltip('Marquer comme lue'), findsNothing);
    await tester.pumpWidget(const SizedBox());
  });
}
