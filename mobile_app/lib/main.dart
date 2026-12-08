import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  runApp(const DeteksiBarcodeApp());
}

class DeteksiBarcodeApp extends StatelessWidget {
  const DeteksiBarcodeApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Deteksi Barcode Obat',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF0B1118),
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF0D9488),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: const HomePage(),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final ImagePicker _picker = ImagePicker();
  final TextEditingController _barcodeCtrl = TextEditingController();

  String _apiUrl = 'http://192.168.1.10:8000';
  String _groqKey = '';
  File? _selectedImage;
  bool _loading = false;
  Map<String, dynamic>? _result;
  String? _errorText;

  @override
  void initState() {
    super.initState();
    _loadSettings();
  }

  Future<void> _loadSettings() async {
    final prefs = await SharedPreferences.getInstance();
    setState(() {
      _apiUrl = prefs.getString('api_url') ?? 'http://192.168.1.10:8000';
      _groqKey = prefs.getString('groq_key') ?? '';
    });
  }

  Future<void> _saveSettings(String url, String groqKey) async {
    final prefs = await SharedPreferences.getInstance();
    final cleanedUrl = url.trim().replaceAll(RegExp(r'/+$'), '');
    await prefs.setString('api_url', cleanedUrl);
    await prefs.setString('groq_key', groqKey.trim());
    setState(() {
      _apiUrl = cleanedUrl;
      _groqKey = groqKey.trim();
    });
  }

  Future<void> _pickImage(ImageSource source) async {
    final XFile? file = await _picker.pickImage(
      source: source,
      imageQuality: 92,
      maxWidth: 1200,
    );
    if (file == null) return;
    setState(() {
      _selectedImage = File(file.path);
      _result = null;
      _errorText = null;
    });
    await _analyze(includeLlama: false);
  }

  Future<void> _analyze({required bool includeLlama}) async {
    if (_selectedImage == null) return;
    setState(() {
      _loading = true;
      _errorText = null;
    });

    try {
      final uri = Uri.parse('$_apiUrl/analyze');
      final req = http.MultipartRequest('POST', uri)
        ..fields['barcode_override'] = _barcodeCtrl.text.trim()
        ..fields['include_llama'] = includeLlama.toString()
        ..fields['groq_api_key'] = _groqKey
        ..files.add(await http.MultipartFile.fromPath('file', _selectedImage!.path));

      final streamed = await req.send().timeout(const Duration(seconds: 45));
      final body = await streamed.stream.bytesToString();
      if (streamed.statusCode != 200) {
        throw Exception('Server ${streamed.statusCode}: $body');
      }

      final data = jsonDecode(body) as Map<String, dynamic>;
      setState(() {
        _result = data;
        if ((data['barcode'] ?? '').toString().isNotEmpty && _barcodeCtrl.text.trim().isEmpty) {
          _barcodeCtrl.text = data['barcode'].toString();
        }
      });
    } catch (e) {
      setState(() {
        _errorText = 'Gagal terhubung ke server API ($_apiUrl): $e';
      });
    } finally {
      setState(() => _loading = false);
    }
  }

  void _openSettingsDialog() {
    final urlCtrl = TextEditingController(text: _apiUrl);
    final keyCtrl = TextEditingController(text: _groqKey);
    showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Pengaturan Server & Llama'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            TextField(
              controller: urlCtrl,
              decoration: const InputDecoration(
                labelText: 'Alamat Server API',
                hintText: 'http://192.168.1.10:8000',
              ),
            ),
            const SizedBox(height: 12),
            TextField(
              controller: keyCtrl,
              obscureText: true,
              decoration: const InputDecoration(
                labelText: 'Kunci API Groq (opsional)',
                hintText: 'gsk_...',
              ),
            ),
          ],
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Batal')),
          FilledButton(
            onPressed: () {
              _saveSettings(urlCtrl.text, keyCtrl.text);
              Navigator.pop(ctx);
            },
            child: const Text('Simpan'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final status = _result?['status']?.toString();
    final confidence = (_result?['confidence'] as num?)?.toDouble() ?? 0.0;
    final medicine = _result?['medicine'] as Map<String, dynamic>?;
    final llamaText = _result?['llama_analysis']?.toString() ?? '';

    return Scaffold(
      appBar: AppBar(
        title: const Text('Deteksi Barcode Obat'),
        backgroundColor: const Color(0xFF131C26),
        actions: [
          IconButton(
            icon: const Icon(Icons.settings),
            tooltip: 'Pengaturan Server',
            onPressed: _openSettingsDialog,
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Row(
            children: [
              Expanded(
                child: FilledButton.icon(
                  onPressed: _loading ? null : () => _pickImage(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Kamera'),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: _loading ? null : () => _pickImage(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library),
                  label: const Text('Galeri'),
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          TextField(
            controller: _barcodeCtrl,
            keyboardType: TextInputType.number,
            decoration: InputDecoration(
              labelText: 'Nomor Barcode EAN-13 (opsional / manual)',
              border: const OutlineInputBorder(),
              suffixIcon: IconButton(
                icon: const Icon(Icons.search),
                onPressed: _selectedImage == null || _loading
                    ? null
                    : () => _analyze(includeLlama: false),
              ),
            ),
          ),
          if (_selectedImage != null) ...[
            const SizedBox(height: 14),
            ClipRRect(
              borderRadius: BorderRadius.circular(10),
              child: Image.file(_selectedImage!, height: 180, fit: BoxFit.contain),
            ),
          ],
          if (_loading) ...[
            const SizedBox(height: 20),
            const Center(child: CircularProgressIndicator()),
          ],
          if (_errorText != null) ...[
            const SizedBox(height: 14),
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: Colors.red.withValues(alpha: 0.14),
                borderRadius: BorderRadius.circular(10),
                border: Border.all(color: Colors.redAccent.withValues(alpha: 0.4)),
              ),
              child: Text(_errorText!),
            ),
          ],
          if (_result != null) ...[
            const SizedBox(height: 16),
            Container(
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: (status == 'asli' ? const Color(0xFF0D9488) : Colors.red)
                    .withValues(alpha: 0.14),
                borderRadius: BorderRadius.circular(10),
                border: Border.all(
                  color: (status == 'asli' ? const Color(0xFF2DD4BF) : Colors.redAccent)
                      .withValues(alpha: 0.45),
                ),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    status == 'asli' ? 'Status Visual: BARCODE ASLI' : 'Status Visual: PALSU / MENCURIGAKAN',
                    style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                  ),
                  const SizedBox(height: 4),
                  Text('Keyakinan MobileNetV2: ${(confidence * 100).toStringAsFixed(2)}%'),
                  Text('Barcode: ${(_result!['barcode'] ?? '').toString().isEmpty ? '-' : _result!['barcode']}'),
                ],
              ),
            ),
            if (medicine != null) ...[
              const SizedBox(height: 12),
              Card(
                color: const Color(0xFF131C26),
                child: Padding(
                  padding: const EdgeInsets.all(14),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        medicine['name'] ?? '',
                        style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                      ),
                      Text(
                        medicine['manufacturer'] ?? '',
                        style: const TextStyle(color: Color(0xFF2DD4BF), fontSize: 13),
                      ),
                      const Divider(height: 18),
                      Text('Komposisi: ${medicine['composition']}'),
                      const SizedBox(height: 6),
                      Text('Kegunaan: ${medicine['uses']}'),
                      const SizedBox(height: 6),
                      Text('Efek Samping: ${medicine['side_effects']}'),
                    ],
                  ),
                ),
              ),
            ],
            const SizedBox(height: 12),
            FilledButton(
              onPressed: _loading ? null : () => _analyze(includeLlama: true),
              child: const Text('Minta Penjelasan Llama'),
            ),
            if (llamaText.isNotEmpty) ...[
              const SizedBox(height: 12),
              Card(
                color: const Color(0xFF131C26),
                child: Padding(
                  padding: const EdgeInsets.all(14),
                  child: Text(llamaText),
                ),
              ),
            ],
          ],
        ],
      ),
    );
  }
}
