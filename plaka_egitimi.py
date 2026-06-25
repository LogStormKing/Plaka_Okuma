from ultralytics import YOLO

if __name__ == '__main__':
    # Sıfır kilometre YOLOv8n modelini çağırıyoruz
    model = YOLO("yolov8n.pt") 

    print("[*] 6'lı Dev Veri Seti İle Yapay Zeka Eğitimi Başlıyor...")

    sonuclar = model.train(
        data="Master_Dataset/data.yaml", 
        epochs=100,      
        imgsz=640,       
        batch=32,        # Güçlü RTX 4080 için ideal batch boyutu
        device=0,        # CUDA GPU zorunlu
        name="kusursuz_plaka_modeli" 
    )

    print("[+] Eğitim bitti! Kusursuz model 'runs/detect/kusursuz_plaka_modeli/weights/best.pt' konumunda hazır.")