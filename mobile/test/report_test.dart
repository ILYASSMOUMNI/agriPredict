import 'package:agripredict/api.dart';
import 'package:agripredict/report.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  test('report returns the PDF payload from the analysis route', () async {
    final api = ApiClient(
      client: MockClient((request) async {
        expect(request.url.path, '/api/v1/diagnoses/example/report');
        return http.Response('%PDF-1.4\n', 200);
      }),
    );
    addTearDown(api.close);
    expect(String.fromCharCodes(await api.report('example')), '%PDF-1.4\n');
  });

  testWidgets('failed report can be retried from the PDF screen', (
    tester,
  ) async {
    var calls = 0;
    final api = ApiClient(
      client: MockClient((request) async {
        calls++;
        if (calls == 1) return http.Response('<html>unexpected</html>', 200);
        return http.Response('{"detail":"Rapport indisponible."}', 404);
      }),
    );
    addTearDown(api.close);

    await tester.pumpWidget(
      MaterialApp(
        home: ReportPage(id: 'example', api: api),
      ),
    );
    await tester.pumpAndSettle();
    expect(
      find.text('Le serveur n’a pas renvoyé un rapport PDF valide.'),
      findsOneWidget,
    );
    await tester.tap(find.text('Réessayer'));
    await tester.pumpAndSettle();
    expect(find.text('Rapport indisponible.'), findsOneWidget);
    expect(calls, 2);
    expect(
      tester
          .widget<IconButton>(
            find.widgetWithIcon(IconButton, Icons.download_outlined),
          )
          .onPressed,
      isNull,
    );
  });
}
