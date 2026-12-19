# LTX-Video Studio

مشروع لتحويل صورة إلى فيديو باستخدام LTX-Video على Google Colab.

## التشغيل على Colab

1. ارفع `LTX_Video_Studio.ipynb` إلى مستودع GitHub وافتحه في Colab.
2. اختر GPU من `Runtime > Change runtime type`.
3. شغّل خلية الإعداد؛ ستسحب أحدث نسخة من فرع `main` وتثبت المتطلبات.
4. شغّل خلية التطبيق، وارفع صورة واكتب وصف الحركة.

يُحفظ الفيديو في `/content`. لتخزينه على Google Drive غيّر `launch(save_to_drive=False)` إلى `launch(save_to_drive=True)` في خلية التطبيق.

## الأسرار والتوكنات

- لا تضع أي Token داخل ملفات المشروع أو الـNotebook، ولا تشفّره بغرض تجاوز فحص GitHub. التشفير مع مفتاح فك التشفير داخل الكود لا يحمي السر.
- ألغِ أي توكن سبق نشره، وأنشئ بديلًا بصلاحيات محدودة.
- للمستودع الخاص: أضف Secret باسم `GITHUB_TOKEN` في إعدادات Colab. لا حاجة إليه إذا كان المستودع عامًا.
- أضف Secret باسم `HF_TOKEN` فقط إذا طلب Hugging Face المصادقة لتنزيل النموذج.
- لا ترفع `.env` أو ملفات الفيديو أو أوزان النموذج إلى GitHub.

## ربط المستودع

من مجلد المشروع على جهازك:

```powershell
git add .
git commit -m "Initial LTX Video Studio project"
git push -u origin main
```

عنوان المستودع مضبوط كـ `origin` محليًا. عند تعديل ملفات Python، ارفع التغييرات إلى `main`؛ في بداية جلسة Colab التالية ستُسحب التحديثات تلقائيًا. إذا كانت هناك تعديلات محلية داخل نسخة Colab تمنع التحديث السريع، سيظهر خطأ بدل الكتابة فوقها.

## بنية المشروع

- `src/ltx_video_studio.py`: تحميل النموذج، التوليد، وواجهة الاستخدام.
- `LTX_Video_Studio.ipynb`: مزامنة `main` وتثبيت المتطلبات وتشغيل التطبيق.
- `requirements-colab.txt`: حزم بيئة Colab.
