@'
# OCR ve NLP Tabanlı Sınav Değerlendirme Sistemi

Bu proje, açık uçlu sınav cevaplarını değerlendirme sürecinde öğretmene destek olmak amacıyla geliştirilmiş bir web tabanlı değerlendirme sistemidir.

Sistem, öğrenci cevabını metin olarak değerlendirebilir veya el yazısı cevap fotoğrafını OCR ile okuyarak öğretmen kontrolüne sunabilir. Nihai puanlama, öğretmen tarafından kontrol edilen metin üzerinden NLP modeliyle yapılır.

## Projenin Amacı

Açık uçlu sınav cevaplarının değerlendirilmesi zaman alıcı olabilir. Bu proje, öğretmene yardımcı olmak için:

- El yazısı cevap fotoğrafından OCR ile metin çıkarır.
- OCR sonucunu öğretmene düzenlenebilir şekilde gösterir.
- Öğretmen tarafından kontrol edilen metni cevap anahtarıyla karşılaştırır.
- Anlamsal benzerlik ve anahtar kavram başarısına göre puan önerisi üretir.
- Eksik ve bulunan anahtar kavramları gösterir.

Bu sistem öğretmenin yerine geçmez; öğretmene karar destek aracı olarak çalışır.

## Temel Özellikler

- Metin tabanlı cevap değerlendirme
- Fotoğraftan OCR ön okuma
- Öğretmen kontrollü OCR düzeltme alanı
- NLP tabanlı anlamsal benzerlik analizi
- Anahtar kavram kontrolü
- Önerilen puan hesaplama
- Bulunan ve eksik kavramları gösterme
- Fotoğraf kalite analizi
- Modern ve responsive web arayüzü
- GPU destekli EasyOCR kullanımı

## Kullanılan Teknolojiler

- Python
- FastAPI
- HTML, CSS, JavaScript
- OpenCV
- EasyOCR
- Sentence Transformers
- PyTorch
- FontAwesome
- Google Fonts

## Proje Yapısı

```text
sinav-nlp-degerlendirme/
│
├── main.py
├── scorer.py
├── ocr_engine.py
├── image_quality.py
├── index.html
├── requirements.txt
├── .gitignore
└── README.md
