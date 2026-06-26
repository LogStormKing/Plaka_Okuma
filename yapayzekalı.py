import cv2
import re
import numpy as np
from collections import Counter
import math
from ultralytics import YOLO
from paddleocr import PaddleOCR
import os
from queue import Queue
from threading import Thread
import time
from rapidfuzz import fuzz

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ==========================================
# 1. AYARLAR VE KONTROL PANELİ
# ==========================================
MODEL_YOLU = "teknofest_model.pt" 
VIDEO_YOLU = "test_videosu.mp4"   # Test etmek istediğin videonun adını buraya yaz

model = YOLO(MODEL_YOLU)

print("[BİLGİ] OCR motoru (PaddleOCR) başlatılıyor. Lütfen bekleyin...")
okuyucu = PaddleOCR(use_angle_cls=False, lang='en', use_gpu=False, show_log=False)

class AsenkronVideoOkuyucu:
    def __init__(self, yol, kuyruk_boyutu=128):
        self.cap = cv2.VideoCapture(yol)
        self.kuyruk = Queue(maxsize=kuyruk_boyutu)
        self.durduruldu = False
        self.genislik = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.yukseklik = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))

    def baslat(self):
        t = Thread(target=self.guncelle, args=())
        t.daemon = True
        t.start()
        return self

    def guncelle(self):
        while not self.durduruldu:
            if not self.kuyruk.full():
                ret, frame = self.cap.read()
                if not ret:
                    self.durduruldu = True
                    return
                self.kuyruk.put(frame)
            else:
                time.sleep(0.01) 

    def oku(self):
        return self.kuyruk.get()

    def devami_var_mi(self):
        return not self.kuyruk.empty() or not self.durduruldu

    def durdur(self):
        self.durduruldu = True
        self.cap.release()

# ==========================================
# 3. TR PLAKA KURALLARI VE FORMATLAMA
# ==========================================
def plaka_akilli_duzelt(ham_metin):
    metin = re.sub(r'[^A-Z0-9]', '', ham_metin.upper())
    if metin.startswith("TR"): metin = metin[2:]
    if len(metin) < 5: return None
    
    #RAKAM KORUMASI (Bulanıklık halüsinasyonlarını engeller)
    sadece_rakam_mi = re.sub(r'[^0-9]', '', metin)
    if len(sadece_rakam_mi) == len(metin):
        return None
        
    rakama_cevir = {'O': '0', 'I': '1', 'L': '1', 'S': '5', 'G': '6', 'Z': '2', 'Q': '0'}
    harfe_cevir = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B'}
    
    Karakterler = list(metin)
    
    # İlk 2 karakteri KESİN rakama çevir (İl kodu)
    for i in range(min(2, len(Karakterler))):
        if Karakterler[i] in rakama_cevir: Karakterler[i] = rakama_cevir[Karakterler[i]]
        
    duzeltilmis_metin = "".join(Karakterler)
    
    # Genel OCR toparlama şablonumuz
    kural = r"^(\d{2})([A-Z]{1,3})(\d{2,5})$"
    eslesme = re.search(kural, duzeltilmis_metin)
    
    if not eslesme:
        # OCR harf ve rakamı bitişik okuduysa esnek arama yap
        kural_esnek = r"(\d{2})([A-Z0-9]{1,3})(\d{2,5})"
        eslesme = re.search(kural_esnek, duzeltilmis_metin)
        
    if eslesme:
        il_kodu = eslesme.group(1)
        harf_grubu = list(eslesme.group(2))
        son_rakamlar = list(eslesme.group(3))
        
        # Ortayı harfe, sonu rakama zorla
        for i in range(len(harf_grubu)):
            if harf_grubu[i] in harfe_cevir: harf_grubu[i] = harfe_cevir[harf_grubu[i]]
        harf_grubu = "".join(harf_grubu)
        
        for i in range(len(son_rakamlar)):
            if son_rakamlar[i] in rakama_cevir: son_rakamlar[i] = rakama_cevir[son_rakamlar[i]]
        son_rakamlar = "".join(son_rakamlar)
            
        tam_plaka = f"{il_kodu}{harf_grubu}{son_rakamlar}"
        
        # FTR belgesindeki regex kuralının boşluksuz, normalize edilmiş hali
        teknofest_kurali = r"^(0[1-9]|[1-7][0-9]|8[01])([A-Z]\d{4,5}|[A-Z]{2}\d{3,4}|[A-Z]{3}\d{2,3})$"
        if re.match(teknofest_kurali, tam_plaka):
            return tam_plaka
            
    return None

# ==========================================
# 4. ANA İŞLEME DÖNGÜSÜ
# ==========================================
video_akisi = AsenkronVideoOkuyucu(VIDEO_YOLU).baslat()
son_okunan_plakalar, arac_oy_havuzlari, arac_son_merkezler = {}, {}, {}

print("[BİLGİ] Video kaynağı bağlandı. Analiz işlemi başlatılıyor...\n")
print("-" * 60)
print(f"{'DURUM':<15} | {'ARAÇ ID':<10} | {'TESPİT EDİLEN PLAKA':<20} | {'DOGRULAMA'}")
print("-" * 60)

while video_akisi.devami_var_mi():
    if video_akisi.kuyruk.empty():
        continue
        
    frame = video_akisi.oku()
    ekran_boyu = frame.shape[0]

    # Model boyutunu 640'a indirdik ve siyah araçları da görsün diye güveni %5'e (0.05) çektik
    sonuclar = model.track(frame, conf=0.05, imgsz=640, persist=True, tracker="bytetrack.yaml", verbose=False)
    
    if sonuclar[0].boxes.id is not None:
        kutular = sonuclar[0].boxes.xyxy.cpu().numpy()
        ids = sonuclar[0].boxes.id.cpu().numpy().astype(int)

        for kutu, tid in zip(kutular, ids):
            x1, y1, x2, y2 = map(int, kutu)
            h = y2 - y1
            w = x2 - x1
            
            if h == 0 or w == 0: continue

            if tid not in arac_oy_havuzlari:
                eski_id_bulundu = False
                for eski_id, (old_cx, old_cy) in arac_son_merkezler.items():
                    if math.hypot(((x1+x2)//2) - old_cx, ((y1+y2)//2) - old_cy) < 250: 
                        arac_oy_havuzlari[tid] = arac_oy_havuzlari[eski_id].copy() 
                        son_okunan_plakalar[tid] = son_okunan_plakalar.get(eski_id, "")
                        eski_id_bulundu = True; break
                if not eski_id_bulundu: arac_oy_havuzlari[tid] = Counter()

            arac_son_merkezler[tid] = (((x1+x2)//2), ((y1+y2)//2))
            cy = (y1 + y2) // 2

            # Oylama sayısını 5'te tutuyoruz
            if sum(arac_oy_havuzlari[tid].values()) < 5 and (ekran_boyu * 0.10 < cy < ekran_boyu * 0.90):
                
                # Etraftaki fazlalıkları (mavi TR, tampon vs.) atıp %5 nefes payı ile daraltıyoruz
                pad_w = int(w * 0.05) 
                pad_h = int(h * 0.05)
                
                x1_final = max(0, x1 - pad_w)
                y1_final = max(0, y1 - pad_h)
                x2_final = min(frame.shape[1], x2 + pad_w)
                y2_final = min(frame.shape[0], y2 + pad_h)
                
                plaka_alani = frame[y1_final:y2_final, x1_final:x2_final]
                
                if plaka_alani.size > 0:
                    # Görüntüyü büyütüp okunabilirliği artırıyoruz (Saf Görüntü)
                    big = cv2.resize(plaka_alani, (0,0), fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                    gri = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
                    ferah_plaka = cv2.copyMakeBorder(gri, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=[255, 255, 255])
                    
                    ocr_res = okuyucu.ocr(ferah_plaka, cls=False)
                    
                    if ocr_res and len(ocr_res) > 0 and ocr_res[0] is not None:
                        dogrulanmis_plaka = None
                        tum_satir_metni = ""
                        
                        # X Koordinatına Göre Soldan Sağa Sıralama
                        sirali_sonuclar = sorted(ocr_res[0], key=lambda x: x[0][0][0])
                        
                        for satir in sirali_sonuclar:
                            metin = satir[1][0]
                            guven_skoru = satir[1][1]
                            
                            # GÜVEN BARAJI: %40 (Saçma halüsinasyonları engeller)
                            if guven_skoru > 0.40:
                                tum_satir_metni += metin
                                
                        dogrulanmis = plaka_akilli_duzelt(tum_satir_metni)
                        if dogrulanmis: 
                            dogrulanmis_plaka = dogrulanmis

                        if dogrulanmis_plaka:
                            arac_oy_havuzlari[tid][dogrulanmis_plaka] += 1
                            son_okunan_plakalar[tid] = arac_oy_havuzlari[tid].most_common(1)[0][0]
                            
                            # Profesyonel Canlı Log
                            onay_sayisi = sum(arac_oy_havuzlari[tid].values())
                            print(f"[CANLI OKUMA]   | {tid:<10} | {son_okunan_plakalar[tid]:<20} | {onay_sayisi}/5")

            # Ekranda plaka çizimi
            if tid in son_okunan_plakalar and sum(arac_oy_havuzlari[tid].values()) >= 1:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(frame, son_okunan_plakalar[tid], (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2) 

    cv2.imshow("Teknofest Plaka Tanima", cv2.resize(frame, (1280, 720)))
    if cv2.waitKey(1) & 0xFF == ord('q'): break

video_akisi.durdur()
cv2.destroyAllWindows()

# ==========================================
# 5. FİNAL JÜRİ RAPORU (PROFESYONEL TABLO)
# ==========================================
print("\n")
print("=" * 60)
print(" PLAKA TANIMA SİSTEMİ - NİHAİ İŞLEM RAPORU ".center(60))
print("=" * 60)

arac_en_iyi_plakalari = {}

if len(arac_oy_havuzlari) > 0:
    for tid, havuz in arac_oy_havuzlari.items():
        if len(havuz) > 0:
            en_populer_plaka, oy = havuz.most_common(1)[0]
            if oy >= 1: 
                arac_en_iyi_plakalari[tid] = (en_populer_plaka, oy)

    temizlenmis_liste = {}
    for tid, (plaka, oy) in arac_en_iyi_plakalari.items():
        birlestirildi_mi = False
        for temiz_plaka in temizlenmis_liste.keys():
            if fuzz.ratio(plaka, temiz_plaka) >= 85: 
                temizlenmis_liste[temiz_plaka] += oy 
                birlestirildi_mi = True
                break
        if not birlestirildi_mi:
            temizlenmis_liste[plaka] = oy

    bulunan_arac_sayisi = 0
    print(f"{'SIRA':<6} | {'ARAÇ PLAKASI':<20} | {'DOĞRULAMA SAYISI'}")
    print("-" * 60)
    
    for plaka, toplam_oy in sorted(temizlenmis_liste.items(), key=lambda x: x[1], reverse=True):
        if toplam_oy >= 1: 
            bulunan_arac_sayisi += 1
            print(f"{bulunan_arac_sayisi:<6} | {plaka:<20} | {toplam_oy} kez doğrulandı")

    if bulunan_arac_sayisi == 0:
        print("[UYARI] Sistem araçları algıladı ancak kurallara uygun geçerli plaka tespit edilemedi.")
else:
    print("[UYARI] Sistem hiçbir araç veya plaka tespit edemedi.")
print("=" * 60)
print("[BİLGİ] İşlem başarıyla tamamlandı.\n")