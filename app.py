import os
import cv2
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
import numpy as np
from PIL import Image, ImageStat

st.set_page_config(page_title="TaniCabai AI", page_icon="🌶️", layout="centered")

@st.cache_resource
def load_models():
    model_cabai = tf.keras.models.load_model("model_tanicabai_mobilenetv2.h5")
    model_filter = MobileNetV2(weights="imagenet")
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return model_cabai, model_filter, face_cascade

try:
    model, filter_model, face_cascade = load_models()
except Exception as e:
    st.error(
        "❌ Gagal memuat model! Pastikan file `model_tanicabai_mobilenetv2.h5` berada di folder yang sama dengan `app.py`.\n\n"
        f"Detail error: `{e}`"
    )
    st.stop()

if os.path.exists("kelas_cabai.txt"):
    with open("kelas_cabai.txt", "r") as f:
        CLASS_NAMES = [line.strip() for line in f if line.strip()]
else:
    jumlah_output_model = model.output_shape[-1]
    CLASS_NAMES = ['BacterialSpot', 'CurlVirus', 'HealthyLeaf'] if jumlah_output_model == 3 else ['BacterialSpot', 'HealthyLeaf']

INFO_DIAGNOSIS = {
    "BacterialSpot": {
        "judul": "Terdeteksi Penyakit Bercak Bakteri (Bacterial Spot)",
        "penyebab": "Bakteri Xanthomonas campestris pv. vesicatoria",
        "status": "error",
        "deskripsi": "Daun menunjukkan bercak cokelat kehitaman yang dapat meluas, menguning, dan menyebabkan daun gugur lebih awal.",
        "solusi": [
            "Pangkas dan musnahkan (bakar/kubur) daun yang terinfeksi berat agar tidak menular.",
            "Hindari penyiraman dari atas tajuk daun untuk menekan kelembapan.",
            "Semprotkan bakterisida berbahan aktif Tembaga Hidroksida sesuai dosis anjuran."
        ]
    },
    "CurlVirus": {
        "judul": "Terdeteksi Penyakit Keriting Daun Kuning (Curl Virus)",
        "penyebab": "Begomovirus / Gemini Virus (ditularkan oleh hama kutu kebul Bemisia tabaci)",
        "status": "error",
        "deskripsi": "Daun mengalami klorosis (menguning), tulang daun menebal, tepi daun menggulung/melengkung ke atas, dan pertumbuhan pucuk menjadi kerdil.",
        "solusi": [
            "Pasang perangkap likat kuning (yellow sticky trap) di sekitar lahan untuk menangkap vektor kutu kebul.",
            "Cabut dan musnahkan tanaman yang terinfeksi parah sejak dini agar tidak menulari tanaman sehat.",
            "Semprotkan insektisida nabati (minyak mimba / ekstrak bawang putih) pada bagian bawah permukaan daun."
        ]
    },
    "HealthyLeaf": {
        "judul": "Tanaman Cabai Sehat (Healthy Leaf)",
        "penyebab": "Tidak ditemukan infeksi patogen pada citra daun",
        "status": "success",
        "deskripsi": "Permukaan daun tampak hijau segar merata tanpa bercak nekrosis maupun gejala keriting virus.",
        "solusi": [
            "Pertahankan jadwal penyiraman teratur pada area perakaran.",
            "Lakukan pemupukan berimbang (NPK) sesuai fase pertumbuhan tanaman.",
            "Pantau bagian bawah daun secara berkala dari hama kutu kebul."
        ]
    }
}

KATA_KUNCI_DITOLAK = {
    "person", "man", "woman", "boy", "girl", "face", "suit", "jersey", "shirt", "jean", "trench_coat",
    "lab_coat", "sunglasses", "wig", "mask", "hand", "finger", "shoe", "sandal", "sneaker", "bow_tie",
    "neck_brace", "barbershop", "hair_spray", "lipstick", "lotion", "band_aid", "pajama", "sweatshirt",
    "car", "bus", "truck", "motorcycle", "bicycle", "wheel", "street", "building", "house", "room",
    "monitor", "screen", "laptop", "notebook", "cellular_telephone", "keyboard", "mouse", "desk", "chair",
    "cat", "dog", "bird", "fish", "insect", "butterfly", "bee", "spider",
    "seashore", "lakeside", "mountain", "valley", "volcano", "cliff", "sky", "cloud",
    "plate", "cup", "bottle", "bowl", "pizza", "burger", "cake", "bread", "book", "paper", "web_site"
}

def validasi_objek_daun(pil_img, pil_fokus):
    """Validasi: tolak wajah manusia (Haar Cascade), langit/benda, dan pastikan ada daun vegetasi."""
    rgb_img = pil_img.convert("RGB")
    
    # 1. Cek pencahayaan
    stat = ImageStat.Stat(rgb_img.convert("L"))
    cerah = stat.mean[0]
    if cerah < 25:
        return False, "Gambar terlalu gelap. Gunakan pencahayaan yang cukup."
    if cerah > 240:
        return False, "Gambar terlalu silau/terang. Pastikan tekstur daun terlihat jelas."

    # 2. Deteksi Wajah Manusia Asli (tidak akan tertukar dengan tanah cokelat)
    gray = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) > 0:
        return False, "Objek terdeteksi sebagai wajah manusia, bukan daun cabai."

    # 3. Cek langit/air dominan
    arr = np.array(rgb_img.resize((120, 120)), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    if np.mean((b > g + 15) & (b > r + 15)) > 0.20:
        return False, "Citra terdeteksi sebagai pemandangan langit/air, bukan foto close-up daun cabai."

    # 4. Pastikan pada area fokus (Auto-ROI) terdapat cukup piksel vegetasi daun (>= 22%)
    arr_f = np.array(pil_fokus.resize((120, 120)), dtype=np.float32)
    rf, gf, bf = arr_f[:, :, 0], arr_f[:, :, 1], arr_f[:, :, 2]
    piksel_daun = (gf > bf + 12) & (gf >= rf * 0.85) & (gf > 40)
    if np.mean(piksel_daun) < 0.22:
        return False, "Objek tidak terdeteksi sebagai daun cabai. Pastikan foto menampilkan daun cabai secara jelas."

    # 5. Cek dengan ImageNet Pre-Filter
    img_224 = np.expand_dims(np.array(rgb_img.resize((224, 224)), dtype=np.float32), axis=0)
    img_224 = preprocess_input(img_224)
    preds_umum = decode_predictions(filter_model.predict(img_224, verbose=0), top=5)[0]
    
    for _, label, prob in preds_umum:
        label_lower = label.lower()
        if prob > 0.15 and any(k in label_lower for k in KATA_KUNCI_DITOLAK):
            return False, f"Gambar terdeteksi sebagai objek non-daun ({label.replace('_', ' ')}). Unggah khusus foto daun cabai."

    return True, "OK"

def fokus_ke_daun(pil_img):
    """Mendeteksi area daun dominan dan memotong background pengganggu."""
    rgb_img = pil_img.convert("RGB")
    w, h = rgb_img.size
    arr = np.array(rgb_img, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    mask_daun = (g > b + 12) & (g > r * 0.85) & (g > 40) & (r < 220)

    if np.mean(mask_daun) > 0.08:
        row_density = np.mean(mask_daun, axis=1)
        col_density = np.mean(mask_daun, axis=0)
        y_idx = np.where(row_density >= 0.15)[0]
        x_idx = np.where(col_density >= 0.15)[0]

        if len(y_idx) > 20 and len(x_idx) > 20:
            y_min, y_max = int(y_idx[0]), int(y_idx[-1])
            x_min, x_max = int(x_idx[0]), int(x_idx[-1])

            pad_x = int((x_max - x_min) * 0.05)
            pad_y = int((y_max - y_min) * 0.05)
            x_min = max(0, x_min - pad_x)
            y_min = max(0, y_min - pad_y)
            x_max = min(w, x_max + pad_x)
            y_max = min(h, y_max + pad_y)

            if (x_max - x_min) > w * 0.25 and (y_max - y_min) > h * 0.25:
                return rgb_img.crop((x_min, y_min, x_max, y_max)), True

    return rgb_img, False

st.title("🌶️ TaniCabai AI")
st.subheader(f"Sistem Deteksi Penyakit Daun Cabai ({len(CLASS_NAMES)} Kelas - MobileNetV2)")
st.info("📸 **Panduan Foto:** Ambil atau unggah foto **daun cabai secara jelas (close-up)**. Foto wajah, benda, atau pemandangan akan ditolak otomatis oleh sistem.")
st.divider()

tab_upload, tab_kamera = st.tabs(["📁 Unggah dari Galeri", "📷 Kamera"])
gambar_input = None

with tab_upload:
    file_upload = st.file_uploader("Unggah foto daun cabai (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if file_upload is not None:
        gambar_input = Image.open(file_upload)

with tab_kamera:
    foto_kamera = st.camera_input("Arahkan kamera ke daun cabai")
    if foto_kamera is not None:
        gambar_input = Image.open(foto_kamera)

if gambar_input is not None:
    gambar_fokus, terpotong = fokus_ke_daun(gambar_input)
    
    if terpotong:
        col_img1, col_img2 = st.columns(2)
        col_img1.image(gambar_input, caption="Citra Asli", use_container_width=True)
        col_img2.image(gambar_fokus, caption="Area Fokus Daun (Auto-ROI)", use_container_width=True)
    else:
        st.image(gambar_input, caption="Citra yang Diuji", use_container_width=True)
    
    if st.button("🔍 Analisis Kondisi Daun", type="primary", use_container_width=True):
        valid, pesan = validasi_objek_daun(gambar_input, gambar_fokus)
        if not valid:
            st.error(f"🚫 Gambar Ditolak Sistem: {pesan}")
            st.info("💡 **Saran:** Pastikan objek utama di dalam bingkai foto adalah **helai daun cabai**, bukan wajah manusia, benda, atau pemandangan.")
        else:
            img_resized = gambar_fokus.convert("RGB").resize((224, 224))
            img_arr = np.array(img_resized, dtype=np.float32)
            img_arr = np.expand_dims(img_arr, axis=0)
            img_arr = preprocess_input(img_arr)
            
            pred = model.predict(img_arr, verbose=0)[0]
            idx = int(np.argmax(pred))
            conf = float(pred[idx]) * 100
            kelas = CLASS_NAMES[idx]
            
            if conf < 55.0:
                st.warning(f"⚠️ Pola Daun Cabai Tidak Dikenali Secara Pasti (Keyakinan: {conf:.2f}%)")
                st.info("Kemungkinan foto terlalu buram, terlalu jauh, atau merupakan jenis daun tanaman lain. Coba foto ulang daun cabai dari jarak lebih dekat.")
            else:
                info = INFO_DIAGNOSIS.get(kelas, {
                    "judul": f"Terdeteksi: {kelas}",
                    "penyebab": "-",
                    "status": "warning",
                    "deskripsi": "Hasil klasifikasi citra daun cabai.",
                    "solusi": ["Lakukan pemeriksaan fisik tanaman secara berkala."]
                })
                
                st.divider()
                if info["status"] == "success":
                    st.success(f"### ✅ {info['judul']}")
                else:
                    st.error(f"### 🚨 {info['judul']}")
                
                col1, col2 = st.columns(2)
                col1.metric("Tingkat Keyakinan AI", f"{conf:.2f}%")
                col2.metric("Kategori Kelas", kelas)
                
                st.write(f"**Penyebab:** {info['penyebab']}")
                st.write(info["deskripsi"])
                
                with st.expander(f"Lihat Rincian Probabilitas {len(CLASS_NAMES)} Kelas"):
                    for i in range(len(pred)):
                        st.write(f"- **{CLASS_NAMES[i]}:** `{pred[i]*100:.2f}%`")
                
                st.markdown("### 🌱 Rekomendasi Penanganan")
                for i, s in enumerate(info["solusi"], 1):
                    st.markdown(f"{i}. {s}")
                
                st.info("💡 *Catatan Etika AI: Hasil diagnosis ini merupakan alat bantu deteksi awal. Untuk serangan berat, konsultasikan dengan penyuluh pertanian setempat.*")