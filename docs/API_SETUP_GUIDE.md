# API Anahtarı Kurulum ve Güvenlik Rehberi

Bu rehber, **3D Üretim Stüdyosu** uygulamasının içinden doğrudan **OpenAI** ve **Google Gemini** görsel üretim motorlarını çalıştırabilmeniz için gereken API anahtarlarının nasıl alınacağını ve uygulamaya nasıl kaydedileceğini adım adım açıklar.

---

## 1. OpenAI API Anahtarı Alma (`OPENAI_API_KEY`)

1. [OpenAI Platform API Keys](https://platform.openai.com/api-keys) sayfasına gidin ve hesabınızla oturum açın.
2. **Billing / Kredi Kontrolü:** Sol menüden **Settings -> Billing** bölümüne girerek hesabınızda aktif kredi bulunduğundan emin olun (Image API çağrıları için bakiye gerekir).
3. **API Keys** sekmesine dönün ve **"+ Create new secret key"** butonuna tıklayın.
4. Anahtara bir isim verin (ör. `3d-studio-app`) ve **Create secret key** ile anahtarı oluşturun.
5. `sk-...` ile başlayan anahtarı kopyalayın (güvenlik nedeniyle bu anahtar bir daha tam olarak gösterilmez).
6. **Kullanılan Güncel Modeller:**
   - Metin/Prompt Optimizasyonu: `gpt-4.1-mini`
   - Görsel Üretimi: `gpt-image-2.5-sunburst` (yüksek hassasiyet) ve `gpt-image-2.5-flare` (hızlı üretim)

---

## 2. Google Gemini API Anahtarı Alma (`GEMINI_API_KEY`)

1. [Google AI Studio API Keys](https://aistudio.google.com/apikey) sayfasına gidin ve Google hesabınızla giriş yapın.
2. **"Create API key"** butonuna tıklayın ve yeni veya mevcut bir Google Cloud projesi seçerek anahtarı oluşturun.
3. `AIza...` ile başlayan anahtarı kopyalayın.
4. **Not:** `gemini-3-pro-image` yüksek detaylı görsel üretimi için Google AI Studio projenizde faturalandırma (Billing) açık olması gerekebilir; `gemini-nano-banana-2.1` standart ve hızlı görsel üretimi için optimize edilmiştir.
5. **Kullanılan Güncel Modeller:**
   - Metin/Prompt Optimizasyonu: `gemini-2.5-flash`
   - Görsel Üretimi: `gemini-nano-banana-2.1` ve `gemini-3-pro-image`

---

## 3. Anahtarları Uygulamaya Girme ve Test Etme

1. `Baslat_3D_Uygulama.bat` dosyasına çift tıklayarak stüdyoyu başlatın.
2. Üstteki **"⚙️ API Anahtarları ve Ayarlar"** sekmesine geçin.
3. İlgili şifre kutularına anahtarları yapıştırın:
   - **OPENAI_API_KEY**
   - **GEMINI_API_KEY**
   - *(Opsiyonel)* Yerel **ComfyUI Adresi** (`http://127.0.0.1:8188`)
4. **"💾 Anahtarları Kaydet ve Test Et"** butonuna tıklayın.
5. Uygulama anahtarları proje kökündeki yerel `.env` dosyasına yazar ve hem OpenAI hem de Gemini API bağlantısını anında test ederek durum raporu gösterir.

---

## 4. Güvenlik ve `.gitignore` Koruması

- API anahtarlarınız yalnızca bilgisayarınızdaki `.env` dosyasında yerel olarak saklanır.
- Proje kökündeki `.gitignore` dosyası `.env` ve `.env.*` dosyalarını otomatik olarak hariç tutar; böylece GitHub veya başka bir depoya kod gönderdiğinizde anahtarlarınız dışarı sızmaz.
- Anahtarlarınızı hiçbir zaman ekran görüntüsüyle veya sohbet üzerinden paylaşmayın.

---

## 5. Sık Karşılaşılan Hata Kodları

| Hata Kodu | Anlamı | Çözüm |
| :--- | :--- | :--- |
| `401 Unauthorized` | API anahtarı geçersiz veya eksik | Anahtarı boşluk bırakmadan tekrar kopyalayıp kaydedin. |
| `403 Forbidden` | Hesap/bölge veya model yetkisi yok | İlgili API panelinden proje/organizasyon izinlerini kontrol edin. |
| `404 Not Found` | Seçili model hesabınızda açık değil | Alternatif modeli seçin (`gpt-image-2.5-flare` veya `gemini-nano-banana-2.1`). |
| `429 Rate Limit / Quota` | Dakikalık istek limiti veya bakiye tükendi | OpenAI/Google Billing bakiyesini kontrol edin veya 1 dakika bekleyin. |
