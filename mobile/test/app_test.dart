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
  });
}
