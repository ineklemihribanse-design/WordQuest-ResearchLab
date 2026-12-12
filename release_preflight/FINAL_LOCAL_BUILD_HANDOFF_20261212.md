# WordQuest AI — Birleşik yayın adayı / derleme teslimi

## Sabit kaynak
- Üretim: release-current d1092b5d2ddc77002a14b6a84f3bb5ee84898ceb
- Aday: feature/release-usability-20261212 c183243531310c869241378408ba9918e8f0ad67
- 18 commit ileride, 0 geride, 16 değişen dosya.
- Aday kaynak hâlâ 1.0.252 / 266. Bu **imzasız test derlemesi**, yeni yayın değil.
- Mevcut yayın APK SHA-256 de8872b66b1c03c037c8901dfbba17813b29b305740c0a4ac83c2bdeebfe775b.
- Beklenen paket com.kelimebulmacasi.a1.practice.fresh.
- Mevcut imza SHA-256 29f9449cef86e511bb8256ca1db58580ff88dd1badd034ff79b81c6df662bce6.

## Yerel derleme (Windows)
Build-PinnedCandidate.ps1 ve verify_apk_pronunciation_assets_v1.py aynı dizinde olmalı.
JDK 17, Android SDK platform 35 / build-tools 35.0.0, Python 3.11+, git ve mevcut yetkili yerel WordQuestAI klonu gerekir.

PowerShell:

```powershell
.\Build-PinnedCandidate.ps1 -Repository "C:\WordQuestAI" -OutputDirectory "C:\WordQuest-QA\candidate-c183243"
```

Klasör yollarını mevcut gerçek yollara uyarlayın. Çıktı klasörü önceden mevcut olmamalı.
Betik uzak dal SHA'larını kontrol eder, ayrı detached worktree açar, tek Gradle worker ile testOfflineUnitTest ve assembleOffline çalıştırır; ZIP hizalaması, paket kimliği, sürüm, IPA ve 18046 OGG arşiv kontrolünü yapar. Başarılı olduğunda imzasız APK, SHA-256 ve derleme kayıtları üretir. Kendi kaynak çalışma dizininizi reset/clean etmez, imza anahtarını istemez, yükleme veya yayın yapmaz.
Betik bu ortamda Windows/Gradle üzerinde çalıştırılmadı.

## Son kapılar — gerçek cihazda
1. Aday kaynak değişirse SHA'yı yeniden sabitleyin. Başarısız Gradle testlerini gizlemeyin.
2. Kullanıcının mevcut telefon ve tablet sürüm kodlarını doğrulayın (yayımlanmış 266 tek başına yeterli değil). Kullanıcı yetkisiyle her ikisinden de yüksek yeni versionCode ve uygun versionName seçin. Orijinal imza anahtarıyla yerelde imzalayın. İmzasız APK'yı mevcut uygulamaya yüklemeyin; uygulamayı kaldırmayın.
3. verify_candidate_upgrade_v1.py ile imza, paket, daha yüksek versionCode ve ses paketlerini doğrulayın. Beklenen sürüm değerlerini açıkça parametre olarak verin.
4. Test profili kullanarak mevcut klasör, kelime, ilerleme, ayar, sohbet ve kayıtlı verilerin yerinde güncelleme sonrası korunduğunu kanıtlayın. Kullanıcı gerçek verisini loglara koymayın.
5. Telefon/tablet: açılış, ekran döndürme, geri tuşu, ayarlar, klasörler, oyun başlat/bitir, Arena davet/maç/geri dönüş; bağlantı kaybı ve yeniden bağlanma.
6. Lena: US/UK seçimi, metin ve ses, mikrofon iptal/izin/hizmet yok, API anahtarı yok veya kota/ağ hatası, sağlayıcı onayı, uzun yanıt ve tekrar deneme, uygulamadan çıkınca sesin kesilmesi. Başarısız konuşma teşhisini kesin hata olarak göstermeyin.
7. IPA: hızlı kelime değiştirme, US/UK, desteklenmeyen kelime, çevrimdışı dinleme. Gerçek cihazda işitilebilir ses kontrolü.
8. Test edilen APK SHA ve kaynak commit eşleşmeli; cihaz/OS ve sonuç kayıtlarıyla ikinci ekibe teslim. Engelleyici sorunlar giderilmeden yayın yok.

## Doğrulanmış durum
- Yayımlanmış APK arşiv/imza denetimi: run 48947673346 başarı.
- Yapısal güncelleme kontrolünün 13 sentetik testi: run 48948893481 başarı.
- Bunlar yeni aday APK'nın derlendiğini, çalıştığını veya kullanıcı verisinin korunduğunu kanıtlamaz.
- Araştırma hedefi ayrı; ContextLab ve GPU işleri kesilmedi.
- Yeni sürüm numarası/ana dal merge/imza/yayın yok. Her iki ekip aynı sabit aday üzerinde çalışmalı.
