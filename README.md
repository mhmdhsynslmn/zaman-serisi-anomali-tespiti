# Zaman Serisi Anomali Tespiti

Bu proje, derin öğrenme tabanlı bir LSTM modeli kullanarak zaman serisi verilerinde anomali tespiti yapar. Kullanıcıya Tkinter tabanlı bir GUI sunar ve CSV dosyalarını yükleyerek anomali analizi gerçekleştirir.

## Özellikler

- CSV formatında zaman serisi verilerini yükleme
- Lookback (pencere boyutu) ve Z-Score hassasiyet değerlerini ayarlama
- LSTM tabanlı yeniden yapılandırma modeli ile anomalileri tespit etme
- Tespit edilen anomalileri tablo halinde gösterme
- Anomali sayısı, oranı ve ortalama hata değerlerini KPI panelinde görüntüleme
- Zaman serisi verisini ve tespit edilen anomalileri grafik üzerinde gösterme

## Nasıl Çalıştırılır

1. Python ortamınızı etkinleştirin.
2. Gerekli paketleri yükleyin:

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib
```

3. Uygulamayı çalıştırın:

```bash
python app.py
```

4. Açılan pencerede `CSV Dosyası Seç` butonuna tıklayın ve analiz etmek istediğiniz CSV dosyasını seçin.

## Proje Yapısı

- `app.py` - Ana uygulama kodu
- `venv/` - Python sanal ortamı (git tarafından yok sayılmalı)

## Örnek Görsel ve Örnek Paket

Aşağıdaki örnek görsel, uygulamanın arayüzünü ve anomali tespit sonuçlarını göstermektedir.

![Örnek Ekran Görüntüsü](Derin Öğrenme ile Zaman Serisi Anomali Tespiti Örneği.png)

Bu projeyi örnek bir paket olarak da indirebilirsiniz:

- `Zaman-Serisi-Anomali-Tespiti-Example.zip`

## GitHub Repo Hazırlığı

Bu klasörde yerel bir Git deposu başlatıldı. GitHub'a yüklemek için bir uzaktan repo (`remote`) ekleyip `git push` yapabilirsiniz.
