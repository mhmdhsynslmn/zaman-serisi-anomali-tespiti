# Zaman Serisi Anomali Tespiti (Time Series Anomaly Detection)

Bu proje, derin öğrenme tabanlı bir LSTM (Long Short-Term Memory) modeli kullanarak zaman serisi verilerinde anomali tespiti gerçekleştiren masaüstü tabanlı bir uygulamadır. Tkinter ile geliştirilen kullanıcı arayüzü sayesinde CSV verileri kolayca yüklenebilir ve analiz sonuçları görselleştirilebilir.

## Öne Çıkan Özellikler

- **Veri Yükleme:** CSV formatındaki zaman serisi verilerini esnek bir şekilde sisteme aktarabilme.
- **Özelleştirilebilir Parametreler:** Lookback (pencere boyutu) ve Z-Score hassasiyet değerlerini kullanıcı arayüzünden dinamik olarak ayarlayabilme.
- **Derin Öğrenme Tabanlı Analiz:** LSTM tabanlı yeniden yapılandırma (reconstruction) modeli ile zaman serisindeki sapmaları ve anomalileri yüksek doğrulukla tespit etme.
- **KPI ve Raporlama Paneli:** Toplam anomali sayısı, anomali oranı ve ortalama hata değerlerini anlık olarak görüntüleme.
- **Gelişmiş Görselleştirme:** Zaman serisi verilerini ve tespit edilen anomalileri Matplotlib tabanlı grafiklerle arayüze yansıtma.

## Proje Mimarisi & Dosya Yapısı

```
├── app.py              # Ana uygulama kodu ve Tkinter arayüzü
├── venv/               # Python sanal ortamı (.gitignore ile hariç tutulmuştur)
└── README.md           # Proje dokümantasyonu
```

## Kurulum ve Çalıştırma

Projeyi yerel ortamınızda çalıştırmak için aşağıdaki adımları takip edebilirsiniz:

1. **Python Ortamınızı Etkinleştirin**

```
# Sanal ortam aktif değilse aktifleştirin
source venv/bin/activate  # macOS / Linux için
venv\Scripts\activate     # Windows için
```

2. **Gerekli Paketleri Yükleyin**

```
pip install pandas numpy scikit-learn tensorflow matplotlib
```

3. **Uygulamayı Çalıştırın**

```
python app.py
```

4. **Kullanım:**
Açılan arayüz penceresinde **"CSV Dosyası Seç"** butonuna tıklayarak analiz etmek istediğiniz veri setini yükleyin ve parametreleri ayarlayarak analizi başlatın.

## Örnek Ekran Görüntüsü

![Örnek Ekran Görüntüsü](./Derin Öğrenme ile Zaman Serisi Anomali Tespiti Örneği.png)

## GitHub'a Gönderim Adımları

Bu klasörde yerel bir Git deposu halihazırda başlatılmıştır. Uzaktan repoya bağlamak ve göndermek için sırasıyla şu komutları kullanabilirsiniz:

```
git remote add origin https://github.com/mhmdhsynslmn/REPI_ADINIZ.git
git branch -M main
git push -u origin main
```
