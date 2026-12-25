# خدمة الـ AI: تفريغ المحاضرات والـ RAG

الجزء ده من مشروع المنصة التعليمية بيحوّل **فيديو أو صوت المحاضرة** إلى **نص بتوقيتات**، والنص ده هو مدخل الـ **RAG** اللي بيطلع منه **Notes** و **Quizzes**.

```
رفع المحاضرة -> Backend -> Transcription -> JSON -> RAG -> Notes (Markdown) + Quiz (JSON)
```

---

## 1. الحالة الحالية (اقرأ ده الأول)

| المكوّن | الحالة |
|---|---|
| سكريبت `transcribe.py` (يتشغّل من الـ terminal) | **اتختبر فعليًا (v2)**: محاضرة عربي 76.9 دقيقة على GPU (Kaggle T4، large-v3) في 955.7 ثانية شامل تنزيل الموديل، 1545 مقطع. على CPU بموديل small الجودة ضعيفة والوقت ~48 دقيقة |
| خدمة FastAPI اللي الباك إند هيكلمها | **اتعملت واتختبرت (v3)** في فولدر `service/` بنفس عقد القسمين 4 و 7. التشغيل والحدود في القسم 7 |
| مرحلة تصحيح المصطلحات بالـ LLM | **اتعملت (v3)** اختيارية وآمنة في `RAG/rag/correct.py`: الأصل مبيتعدلش، والمصحح نسخة منفصلة قابلة للمراجعة |
| الـ RAG وتوليد الـ Notes والـ Quiz (فولدر `RAG/rag`) | **اتختبر على محاضرة حقيقية (v2)**: فهرسة وبحث عربي/إنجليزي رجع مقاطع ذات صلة، وNotes وQuiz اتولدوا بمصادر زمنية حقيقية |

**المطلوب من الباك إند دلوقتي:** يكلم خدمة `service/` بالعقد اللي في القسمين 4 و 7، ويختار مكان الاستضافة اللي هتشغلها على طول.

> ملف `Transcript/Transcript_V.ipynb` (Colab) للتجربة بس، ومش جزء من التسليم.

### جديد في v2 (2026-12-25، بعد اختبار فعلي على محاضرة 76.9 دقيقة)
- **استكمال التفريغ**: التقدم بيتحفظ دوريًا في `<out>_transcript.partial.json`، ولو وقف شغّل نفس الأمر + `--resume` فيكمل من آخر مقطع بدل ما يبدأ من الصفر.
- **`lecture_id` في JSON**: `--lecture-id lec_1` (الافتراضي اسم ملف الخرج) بيكتب `lecture_id` في ناتج التفريغ زي الشكل المتفق عليه.
- **اكتشاف لغة احتياطي**: لو الاكتشاف فشل بيستخدم `--fallback-lang` (الافتراضي `ar`؛ `none` يوقف بخطأ زي زمان). في تشغيل GPU احتجنا `--lang ar` يدويًا، فالأضمن تحدد اللغة لو عارفها.
- **بديل احتياطي لـ Gemini**: لو الموديل الأساسي رجع 429/500/503 بعد إعادة المحاولة، بيقع تلقائيًا على `LLM_FALLBACK_MODEL` (الافتراضي `gemini-3.5-flash-lite`، وهو اللي اشتغل فورًا لما الأساسي وقع 5 مرات بـ 503).
- **محاضرات طويلة**: الـ Notes/Quiz لو النص أطول من `MAX_CONTEXT_CHARS` (الافتراضي 60000 حرف) بيلخصوا مجموعات الأول وبعدين يولدوا من الملخصات، مع الحفاظ على أرقام الأجزاء عشان مصدر الكويز يفضل بتوقيت حقيقي.
- **إصدارات مثبتة** في `RAG/rag/requirements.txt` بالإصدارات المجربة فعليًا.
- **ملحوظة CUDA 13**: على Kaggle وأمثاله، faster-whisper بيحتاج `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` وضبط `LD_LIBRARY_PATH` (التفاصيل في تعليق `Transcript/requirements.txt`). على CPU مش محتاج حاجة.


### جديد في v3 (2026-12-25، خدمة FastAPI + تصحيح مصطلحات)
- **خدمة FastAPI** في `service/app.py` بنفس عقد القسمين 4 و 7: `POST /transcribe` (202 + job_id)، `GET /jobs/{job_id}`، فهرسة وبحث ومذكرة وكويز، و`GET /health`.
- **طابور وحفظ حالة**: شغلانة تفريغ تقيلة واحدة بس في نفس الوقت والباقي بيستنى، وشغلانات الـ RAG ليها طابور منفصل. حالة الشغلانات محفوظة في SQLite، فلو الخدمة وقعت وقامت الشغلانات الناقصة بتتكمل والتفريغ بيستأنف.
- **تحقق من الرفع**: أنواع ملفات مسموحة وحجم أقصى (`MAX_UPLOAD_MB`، الافتراضي 500).
- **نسخة طالب من الكويز**: ابعت `{"student_view": true}` في طلب الكويز وترجع من غير `correct_index` والشرح. من غيرها بترجع كاملة للباك إند، وهو مسؤول ميبعتهاش لمتصفح الطالب.
- **تصحيح مصطلحات آمن** (`RAG/rag/correct.py`): مرحلة اختيارية بتصلّح بس المصطلحات الإنجليزية المكتوبة بحروف عربي أو المشوهة. الأصل مبيتلمسش، والناتج ملف منفصل فيه لكل مقطع `original_text` و`corrected_text` و`changed`. التحقق برمجي: عدد المقاطع والأرقام لازم يطابقوا الأصل وإلا المقطع يرجع لأصله، ولو الـ LLM وقع العملية بتكمل بالأصل. التفعيل: `--correct-terms` في `transcribe.py`، أو `correct_terms=true` في رفع الخدمة، أو مستقل: `python RAG/rag/correct.py lecture_transcript.json`.

### ترتيب الملفات

| المسار | المحتوى |
|---|---|
| `Transcript/` | `transcribe.py` و `requirements.txt` |
| `RAG/rag/` | كود الـ RAG وتصحيح المصطلحات و `requirements.txt` الخاص بيه |
| `service/` | خدمة FastAPI و `requirements.txt` الخاص بيها |

### تقسيم المسؤوليات

| خدمة الـ AI | الباك إند |
|---|---|
| استخراج الصوت وتفريغه | استقبال رفع المحاضرة من المدرس وتخزينها |
| إدارة حالة الـ job | إرسال الملف مع `lecture_id` وحفظ الـ `job_id` |
| إرجاع النص بالتوقيتات | متابعة الحالة وحفظ النتيجة في الداتابيز |
| الـ RAG وتوليد الـ Notes والـ Quiz | عرض النتائج للمدرس والطالب |

---

## 2. المتطلبات والتثبيت

- نسخة Python 3.10 أو أحدث (بيئة التطوير: Python 3.13 على Windows).
- برنامج FFmpeg ويكون موجود في الـ PATH.
- كارت شاشة CUDA **اختياري**: بيسرّع جدًا، ومن غيره السكريبت بيشتغل على الـ CPU ببطء.

محتوى `requirements.txt`:

```
faster-whisper==1.2.1
av<17
```

التثبيت على Windows:

```powershell
winget install ffmpeg
# اقفل PowerShell وافتحه تاني علشان الـ PATH يتحدّث
# من الفولدر الرئيسي للمشروع
cd Transcript
pip install -r requirements.txt
```

أول تشغيل بينزّل موديل Whisper من الإنترنت، فهياخد وقت ومساحة (الموديل الكبير بالجيجابايت).

---

## 3. تشغيل السكريبت

الأوامر من جوه فولدر `Transcript`.

```bash
python transcribe.py lecture.mp4
python transcribe.py lecture.mp4 --subject "Lung diseases"
python transcribe.py lecture.mp4 --glossary terms.txt --corrections fixes.txt
python transcribe.py lecture.mp4 --lang en
python transcribe.py lecture.mp4 --cpu
```

| الاختيار | إلزامي؟ | الوظيفة |
|---|---|---|
| `input` (اسم الملف) | نعم | أي ملف فيديو أو صوت |
| `--subject` | لا | موضوع المحاضرة، بيساعد الموديل في المصطلحات |
| `--glossary` | لا | ملف مصطلحات، كل مصطلح في سطر |
| `--corrections` | لا | ملف تصحيحات بصيغة `الغلط=الصح` |
| `--lang` | لا | تحديد اللغة يدويًا. من غيره بيكتشف عربي أو إنجليزي تلقائيًا |
| `--cpu` | لا | إجبار التشغيل على الـ CPU |

مثال `fixes.txt`:

```
نيمو سوراكس=Pneumothorax
هيمو صوراقس=Hemothorax
```

### المخرجات

| الملف | الاستخدام |
|---|---|
| `<name>_transcript.json` | **مدخل الـ RAG** |
| `<name>_transcript.txt` | النص كامل للقراءة والمراجعة |
| `<name>_transcript.srt` | ترجمة تتعرض على الفيديو |

### إيه اللي بيحصل جوه

1. استخراج الصوت بـ FFmpeg (WAV 16kHz mono) مع تنقية وظبط مستوى الصوت.
2. اكتشاف اللغة من 5 مقاطع موزعة على المحاضرة، مع تحذير لو الثقة أقل من 60%.
3. اختيار الجهاز تلقائيًا (GPU لو شغال، وإلا CPU).
4. التفريغ بإعدادات تقلل التكرار والكلام المختلق (VAD و `condition_on_previous_text=False`).

---

## 4. الـ API (اتنفذ في v3 في `service/`)

الخدمة هتكون **FastAPI منفصلة** الباك إند يكلمها بـ HTTP، فمش مهم الباك إند مكتوب بأي لغة. تفريغ محاضرة ساعة بياخد وقت طويل، علشان كده الشغل بيتم **في الخلفية**.

### `POST /transcribe`

نوع الطلب `multipart/form-data`:

| الحقل | إلزامي؟ | الوصف |
|---|---|---|
| `file` | نعم | ملف المحاضرة |
| `lecture_id` | نعم | رقم المحاضرة في المنصة |
| `language` | لا | القيم `ar` أو `en` أو `auto` (الافتراضي `auto`) |
| `subject` | لا | عنوان أو موضوع المحاضرة |

الرد فورًا بكود `202`:

```json
{
  "job_id": "job_8f3a21",
  "lecture_id": "lec_102",
  "status": "queued"
}
```

### `GET /jobs/{job_id}`

قيم `status`: `queued` ثم `processing` ثم `done` أو `failed`.

أثناء المعالجة (`progress` من 0 لـ 100):

```json
{
  "job_id": "job_8f3a21",
  "lecture_id": "lec_102",
  "status": "processing",
  "progress": 45,
  "result": null,
  "error": null
}
```

عند الفشل:

```json
{
  "job_id": "job_8f3a21",
  "lecture_id": "lec_102",
  "status": "failed",
  "progress": 0,
  "result": null,
  "error": "Could not extract audio from file"
}
```

عند النجاح `status` بتبقى `done` و `result` فيها الـ JSON اللي في القسم 5. ممكن بدل السؤال المتكرر نتفق على **webhook** الخدمة تبعت عليه النتيجة.

### المطلوب من الباك إند

- ابعت المحاضرة **مرة واحدة بس** وقت الرفع، ومتعيدش التفريغ مع كل طلب Notes أو Quiz.
- لو هتسأل عن الحالة (polling)، كل 10 لـ 30 ثانية كفاية.
- متعملش request مستني لحد ما التفريغ يخلص.
- اعرض للمدرس حالة المعالجة، وخليه يقدر يعيد المحاولة لو `failed`.
- حدد أقصى حجم للملف وأنواع الملفات المسموحة.
- خلي خدمة الـ AI داخلية، الباك إند بس اللي يوصلها.

---

## 5. شكل الناتج (مدخل الـ RAG)

ده الشكل المتفق عليه لـ `result`. التوقيتات **بالثواني**.

```json
{
  "lecture_id": "lec_102",
  "source": "lecture.mp4",
  "language": "ar",
  "duration": 21.4,
  "segments": [
    { "start": 0.0, "end": 6.2, "text": "النهارده هنتكلم عن الـ Pleura." },
    { "start": 6.2, "end": 13.8, "text": "عندنا Visceral Pleura و Parietal Pleura." },
    { "start": 13.8, "end": 21.4, "text": "ولو دخل هوا بينهم بنسميها Pneumothorax." }
  ]
}
```

> المثال ده للتوضيح مش ناتج حقيقي. الخدمة هي اللي هتضيف `lecture_id`. لازم نتأكد إن ملف JSON اللي بيطلعه `transcribe.py` مطابق للشكل ده قبل الربط.

### التخزين المقترح

| الجدول | الأعمدة |
|---|---|
| `transcripts` | `lecture_id`, `language`, `duration`, `created_at` |
| `transcript_segments` | `lecture_id`, `segment_index`, `start`, `end`, `text` |

- خزّن النص بـ **UTF-8** (في MySQL استخدم `utf8mb4`).
- احتفظ بالنص الأصلي. لما نضيف تصحيح الـ LLM يتخزن النص المصحح **جنبه** بنفس التوقيتات.

---

## 6. من الترانسكربت للـ Notes والـ Quiz

الخطوات دي تبع جزء الـ AI، وليها نسخة أولى في فولدر `rag` (ما عدا التصحيح). مكتوبة علشان الباك إند يجهّز التخزين والعرض.

1. **تصحيح (اختياري):** الـ LLM يصلّح المصطلحات الإنجليزي المكتوبة بحروف عربي، من غير ما يغيّر أي حاجة تانية.
2. **تقسيم (Chunking):** تجميع الـ segments المتتالية في أجزاء (حوالي 180 كلمة مع تداخل لحد 30). كل جزء يحتفظ بـ `lecture_id` و `start` و `end`.
3. **Embeddings:** باستخدام `multilingual-e5-base`.
4. **التخزين:** في ChromaDB، والبحث متفلتر بـ `lecture_id` علشان المحاضرات متتخلطش.
5. **التوليد:** الـ Notes بصيغة Markdown، والـ Quiz بصيغة JSON، **من محتوى المحاضرة فقط**. الملخص والكويز العادي بياخدوا **كل** الأجزاء، والبحث بيتستخدم لو الكويز على موضوع معين.

شكل مقترح للـ Quiz (ممكن يتعدل بالاتفاق):

```json
{
  "lecture_id": "lec_102",
  "questions": [
    {
      "id": 1,
      "question": "دخول هوا بين طبقتين الـ Pleura اسمه إيه؟",
      "options": ["Hemothorax", "Pneumothorax", "Chylothorax", "Empyema"],
      "correct_index": 1,
      "explanation": "المحاضرة وضحت إن دخول الهوا اسمه Pneumothorax.",
      "source": { "start": 13.8, "end": 21.4 }
    }
  ]
}
```

الحقل `source` بيخلي الطالب يرجع لنفس اللحظة في الفيديو. و `correct_index` بيبدأ من 0، ومينفعش يوصل لمتصفح الطالب قبل ما يجاوب.

---

## 7. تشغيل الـ RAG والـ API المقترح له

### التثبيت والتشغيل (Windows PowerShell)

فولدر `RAG/rag` ليه بيئة و `requirements.txt` منفصلين عن الترانسكربت.

```powershell
cd RAG/rag
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$s = Read-Host "Paste key" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $s).Password.Trim()

python main.py index sample_transcript.json --id lec_1
python main.py search --id lec_1 "Pneumothorax"
python main.py notes --id lec_1
python main.py quiz --id lec_1 --count 5
python main.py quiz --id lec_1 --topic "Pleural Effusion"
```

الـ `index` لازم يتعمل الأول لكل محاضرة. النتايج بتتحفظ في `outputs`. تفعيل البيئة والمفتاح بيتعملوا مع كل شباك PowerShell جديد.

| متغير البيئة | إلزامي؟ | القيمة الافتراضية |
|---|---|---|
| `GEMINI_API_KEY` | لتوليد الـ Notes والـ Quiz | لا يوجد |
| `LLM_MODEL` | لا | `gemini-3.8-flash` |
| `LLM_FALLBACK_MODEL` | لا | `gemini-3.5-flash-lite` |
| `MAX_CONTEXT_CHARS` | لا | `60000` (فوقه الـ Notes/Quiz بيلخصوا مجموعات الأول) |
| `EMBED_MODEL` | لا | `intfloat/multilingual-e5-base` |
| `DB_DIR` | لا | `chroma_db` |

- لو غيرت `EMBED_MODEL` استخدم `DB_DIR` جديد وأعد الفهرسة.
- متبعتش المفتاح أو `.venv` أو `chroma_db` أو `outputs` مع الكود. كل واحد يعمل مفتاحه.
- في الخطة المجانية لـ Gemini البيانات ممكن تتستخدم للتطوير ويراجعها بشر، وشروطه بتمنع استخدامه في تطبيق غالبًا هيستخدمه حد أقل من 18 سنة. راجعوا [الشروط](https://ai.google.dev/gemini-api/terms) قبل النشر.

### الـ Endpoints (اتنفذت في v3)

| الطلب | المدخلات | `result` |
|---|---|---|
| `POST /lectures/{lecture_id}/index` | JSON الترانسكربت (القسم 5) | `{"lecture_id", "chunks_count"}` |
| `GET /lectures/{lecture_id}/search` | `q` و `k` (اختياري) | `{"lecture_id", "results": [{"index", "start", "end", "text"}]}` |
| `POST /lectures/{lecture_id}/notes` | لا يوجد | `{"lecture_id", "notes_markdown"}` |
| `POST /lectures/{lecture_id}/quiz` | `count` و `topic` (اختياري) | JSON الكويز (القسم 6) |

- طلبات `POST` بترجع `job_id` وتتابَع بـ `GET /jobs/{job_id}` زي القسم 4. البحث بيرد مباشرة.
- الكويز ممكن يرجع أسئلة **أقل** من المطلوب.
- خزّنوا الـ Notes والـ Quiz في الداتابيز، ومتولدوهمش مع كل مرة طالب يفتح الصفحة.

---


### تشغيل الخدمة (v3)

من جذر المشروع:

```bash
pip install -r service/requirements.txt
pip install -r Transcript/requirements.txt
export GEMINI_API_KEY=...        # لتوليد المذكرة والكويز وتصحيح المصطلحات
uvicorn service.app:app --host 127.0.0.1 --port 8000
```

- الخدمة بتفضل شغالة طول ما عملية السيرفر والجهاز/الاستضافة شغالين. التشغيل الدائم محتاج استضافة يختارها فريق الباك إند، وده مش جزء من الكود.
- التفريغ بيختار الجهاز لوحده: GPU بموديل `large-v3` لو فيه كارت CUDA، وإلا CPU بموديل `medium` أبطأ. نفس الكود، الأداء حسب الجهاز.
- حدود: شغلانة تفريغ واحدة في نفس الوقت (الباقي في الطابور)، وحجم رفع أقصى `MAX_UPLOAD_MB` (الافتراضي 500)، وحدود Gemini المجانية زي ما هي مع البديل الاحتياطي.
- متغيرات إضافية: `SERVICE_DATA_DIR` (مكان الشغلانات والملفات، الافتراضي `service_data/`)، `WHISPER_MODEL`، `FORCE_CPU=1`، و`TRANSCRIBE_PYTHON` لو بيئة التفريغ منفصلة عن بيئة الخدمة.
- خلي الخدمة داخلية على `127.0.0.1` أو شبكة داخلية، الباك إند بس اللي يوصلها.

## 8. حدود معروفة

- المصطلحات الإنجليزي وسط الكلام العربي ممكن تتكتب بحروف عربي (مثلًا "نيمو سوراكس" بدل Pneumothorax). مرحلة التصحيح الاختيارية (v3) بتصلّح أغلبها في نسخة منفصلة، والأصل بيفضل للمراجعة.
- الدقة بتعتمد على جودة الصوت وحجم الموديل (`large-v3` هو الأنسب للدقة).
- السرعة بتعتمد على السيرفر: من غير GPU التفريغ بطيء.
- يفضّل المدرس يقدر يراجع النص، لأن أي غلط فيه هيظهر في الـ Notes والـ Quiz.

---

## 9. حل المشاكل

| المشكلة | الحل |
|---|---|
| رسالة إن `ffmpeg` مش معروف | اقفل الـ terminal وافتحه تاني، واتأكد من الـ PATH |
| `Error opening input file` | اتأكد من مكان الملف واسمه (مثلًا `lecture.mp4.mp4`) |
| `unexpected keyword argument 'metadata_errors'` | `pip install "av<17"` |
| `Requested float16 compute type` | استخدم آخر نسخة من السكريبت، أو شغّل بـ `--cpu` |
| `input required` | اكتب اسم الملف بعد اسم السكريبت |
| اللغة طلعت غلط | حددها بـ `--lang ar` أو `--lang en` |
| العربي ظاهر معكوس في PowerShell | مشكلة عرض بس، افتح ملف الناتج في محرر نصوص |
| `No module named 'chromadb'` | فعّل البيئة: `.venv\Scripts\Activate.ps1` |
| `UnicodeEncodeError: 'ascii' codec` | المفتاح اتكتب غلط (فيه حروف عربي)، حطه من جديد |
| `مفيش GEMINI_API_KEY` | حط المفتاح في نفس شباك PowerShell |
| `503 UNAVAILABLE` | في v2 بيقع تلقائيًا على `LLM_FALLBACK_MODEL` بعد إعادة المحاولة؛ لو لسه بيقع غيّر `LLM_MODEL` نفسه |
| `429` | وصلت لحد الاستخدام، استنى وجرّب تاني |
| `المحاضرة ... مش متفهرسة` | شغّل `index` بنفس الـ `lecture_id` |
