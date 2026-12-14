import 'package:flutter/material.dart';
import 'ffi/neuro_scholar_ffi.dart';

void main() {
  runApp(const NeuroScholarApp());
}

class NeuroScholarApp extends StatelessWidget {
  const NeuroScholarApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'NeuroScholar AI',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorSchemeSeed: const Color(0xFF1E3A8A),
        useMaterial3: true,
      ),
      home: const Directionality(
        textDirection: TextDirection.rtl,
        child: ScholarHomeScreen(),
      ),
    );
  }
}

class ScholarHomeScreen extends StatefulWidget {
  const ScholarHomeScreen({super.key});

  @override
  State<ScholarHomeScreen> createState() => _ScholarHomeScreenState();
}

class _ScholarHomeScreenState extends State<ScholarHomeScreen> {
  late final NeuroScholarNativeBridge _engine;
  final TextEditingController _queryController = TextEditingController();
  final List> _messages = [];
  int _selectedTab = 0;
  bool _isProUser = false;
  int _dailyQuestionsUsed = 0;

  @override
  void initState() {
    super.initState();
    _engine = NeuroScholarNativeBridge();
    // تحميل مقررات تجريبية مدمجة عند التشغيل الأول
    _engine.addBook(1, 'معمارية الحواسيب والأنظمة المدمجة', {
      12: 'تعليمات ARM64 NEON: هي وحدة معالجة شعاعية بعرض 128-بت تعالج 16 عنصراً في نبضة واحدة لتسريع الذكاء الاصطناعي وتوفير بطارية الهاتف.',
      25: 'ذاكرة الكاش L1: هي أسرع ذاكرة داخل شريحة المعالج وتعمل بزمن وصول لا يتجاوز نانوثانية واحدة.',
    });
    _engine.addBook(2, 'هندسة الذكاء الاصطناعي والتحقق الصوري', {
      44: 'التكميم الرباعي INT8: هو تقنية ضغط تحول الأعداد العشرية إلى أعداد صحيحة 8-بت لتقليص استهلاك الذاكرة بمقدار 4 أضعاف.',
      79: 'مبرهن Z3: هو محرك تحقق منطقي صوري يثبت رياضياً خلو الخوارزميات من أخطاء الفيضان والقسمة على صفر.',
    });
  }

  @override
  void dispose() {
    _engine.dispose();
    _queryController.dispose();
    super.dispose();
  }

  void _handleAsk() {
    final q = _queryController.text.trim();
    if (q.isEmpty) return;

    // تطبيق بوابة الاشتراك المبرهنة رياضياً في Z3
    if (!_isProUser && _dailyQuestionsUsed >= 10) {
      _showPaywallDialog();
      return;
    }

    final sw = Stopwatch()..start();
    final res = _engine.askQuestion(q);
    sw.stop();

    setState(() {
      _dailyQuestionsUsed++;
      _messages.add({'role': 'user', 'text': q});
      _messages.add({
        'role': 'ai',
        'answer': res,
        'latencyMs': (sw.elapsedMicroseconds / 1000.0).toStringAsFixed(2),
      });
      _queryController.clear();
    });
  }

  void _showPaywallDialog() {
    showDialog(
      context: context,
      builder: (ctx) => Directionality(
        textDirection: TextDirection.rtl,
        child: AlertDialog(
          title: const Text('الترقية إلى NeuroScholar Pro'),
          content: const Text(
            'احصل على كتب غير محدودة، أسئلة لا نهائية، وتوليد اختبارات تلقائية بلا إنترنت بفضل محرك ARM64 NEON.\n\n'
            '• اشتراك شهري: \$4.99\n'
            '• باقة الطالب السنوية: \$29.99 (توفير 50%)',
          ),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('لاحقاً')),
            FilledButton(
              onPressed: () {
                setState(() => _isProUser = true);
                Navigator.pop(ctx);
              },
              child: const Text('تفعيل النسخة الكاملة'),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('NeuroScholar — المساعد الدراسي الذكي'),
        actions: [
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 12),
            child: ActionChip(
              avatar: Icon(_isProUser ? Icons.verified : Icons.bolt, size: 18),
              label: Text(_isProUser ? 'PRO نشط' : 'ترقية Pro'),
              onPressed: _showPaywallDialog,
            ),
          )
        ],
      ),
      body: IndexedStack(
        index: _selectedTab,
        children: [
          _buildChatTab(),
          _buildLibraryTab(),
        ],
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _selectedTab,
        onDestinationSelected: (i) => setState(() => _selectedTab = i),
        destinations: const [
          NavigationDestination(icon: Icon(Icons.psychology), label: 'المساعد الموثق'),
          NavigationDestination(icon: Icon(Icons.menu_book), label: 'مكتبتي (Offline)'),
        ],
      ),
    );
  }

  Widget _buildChatTab() {
    return Column(
      children: [
        Container(
          width: double.infinity,
          padding: const EdgeInsets.all(8),
          color: Colors.blue.shade50,
          child: Text(
            '⚡ محرك ARM64 NEON + INT8 نشط بدون إنترنت | الذاكرة المستخدمة: ${(_engine.compressedMemoryBytes / 1024).toStringAsFixed(1)} KB',
            textAlign: TextAlign.center,
            style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
          ),
        ),
        Expanded(
          child: ListView.builder(
            padding: const EdgeInsets.all(12),
            itemCount: _messages.length,
            itemBuilder: (ctx, i) {
              final msg = _messages[i];
              if (msg['role'] == 'user') {
                return Align(
                  alignment: Alignment.centerRight,
                  child: Card(
                    color: Colors.indigo.shade100,
                    child: Padding(
                      padding: const EdgeInsets.all(12),
                      child: Text(msg['text'], style: const TextStyle(fontSize: 15)),
                    ),
                  ),
                );
              }
              final StudyAnswer ans = msg['answer'];
              return Card(
                margin: const EdgeInsets.symmetric(vertical: 6),
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(ans.answerText, style: const TextStyle(fontSize: 15, height: 1.5)),
                      const Divider(),
                      if (ans.isGrounded && ans.citations.isNotEmpty)
                        Text(
                          '📚 المرجع: ${ans.citations.first.bookTitle} — صفحة #${ans.citations.first.pageNumber} '
                          '(${msg['latencyMs']} ms)',
                          style: TextStyle(fontSize: 12, color: Colors.green.shade800, fontWeight: FontWeight.bold),
                        ),
                    ],
                  ),
                ),
              );
            },
          ),
        ),
        Padding(
          padding: const EdgeInsets.all(10),
          child: Row(
            children: [
              Expanded(
                child: TextField(
                  controller: _queryController,
                  decoration: const InputDecoration(
                    hintText: 'اسأل أي سؤال من كتبك ومحاضراتك...',
                    border: OutlineInputBorder(),
                  ),
                  onSubmitted: (_) => _handleAsk(),
                ),
              ),
              const SizedBox(width: 8),
              FilledButton.icon(
                onPressed: _handleAsk,
                icon: const Icon(Icons.send),
                label: const Text('اسأل'),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildLibraryTab() {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        const Text('الكتب المفهرسة محلياً على الهاتف:', style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
        const SizedBox(height: 12),
        ..._engine.bookTitles.entries.map((e) => Card(
              child: ListTile(
                leading: const Icon(Icons.book, color: Colors.indigo),
                title: Text(e.value),
                subtitle: const Text('مضغوط بتقنية INT8 وجاهز للبحث الفوري بدون إنترنت'),
              ),
            )),
      ],
    );
  }
}
