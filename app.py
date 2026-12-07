import os
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np
from PIL import Image, ImageStat

st.set_page_config(page_title="TaniCabai AI", page_icon="🌶️", layout="centered")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_tanicabai_mobilenetv2.h5")

try:
    model = load_model()
except Exception as e:
    st.error(
        "❌ Gagal memuat model! Pastikan file `model_tanicabai_mobilenetv2.h5` berada di folder yang sama dengan `app.py`.\n\n"
        f"Detail error: `{e}`"
    )
    st.stop()

# Baca urutan kelas otomatis dari file kelas_cabai.txt hasil training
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

def fokus_ke_daun(pil_img):
    """Mendeteksi area daun dominan dan memotong background pengganggu (tanah/daun kering/sepatu)."""
    rgb_img = pil_img.convert("RGB")
    w, h = rgb_img.size
    arr = np.array(rgb_img, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Masker area vegetasi daun hidup (hijau/kuning daun), mengabaikan tanah cokelat & objek putih
    mask_daun = (g > b + 12) & (g > r * 0.85) & (g > 40) & (r < 220)

    # Jika area daun terdeteksi cukup jelas, potong otomatis ke area fokus daun utama
    if np.mean(mask_daun) > 0.08:
        # Ambil baris dan kolom yang memiliki kepadatan piksel daun >= 15%
        row_density = np.mean(mask_daun, axis=1)
        col_density = np.mean(mask_daun, axis=0)
        y_idx = np.where(row_density >= 0.15)[0]
        x_idx = np.where(col_density >= 0.15)[0]

        if len(y_idx) > 20 and len(x_idx) > 20:
            y_min, y_max = int(y_idx[0]), int(y_idx[-1])
            x_min, x_max = int(x_idx[0]), int(x_idx[-1])

            # Beri sedikit margin 5% agar tepi daun tidak terpotong
            pad_x = int((x_max - x_min) * 0.05)
            pad_y = int((y_max - y_min) * 0.05)
            x_min = max(0, x_min - pad_x)
            y_min = max(0, y_min - pad_y)
            x_max = min(w, x_max + pad_x)
            y_max = min(h, y_max + pad_y)

            # Pastikan hasil crop proporsional (minimal 25% dari ukuran gambar asli)
            if (x_max - x_min) > w * 0.25 and (y_max - y_min) > h * 0.25:
                return rgb_img.crop((x_min, y_min, x_max, y_max)), True

    return rgb_img, False

def cek_kualitas_dan_daun(pil_img):
    rgb_img = pil_img.convert("RGB")
    
    # 1. Cek pencahayaan
    stat = ImageStat.Stat(rgb_img.convert("L"))
    cerah = stat.mean[0]
    if cerah < 25:
        return False, "Gambar terlalu gelap. Gunakan pencahayaan yang cukup."
    if cerah > 240:
        return False, "Gambar terlalu silau/terang. Pastikan daun terlihat jelas."
    
    # 2. Cek unsur warna vegetasi/daun
    arr = np.array(rgb_img.resize((100, 100)), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    piksel_daun = np.mean((g > b + 8) & (g > 35))
    if piksel_daun < 0.12:
        return False, "Objek tidak terdeteksi sebagai daun cabai. Pastikan foto menampilkan daun cabai secara close-up."
    
    return True, "OK"

st.title("🌶️ TaniCabai AI")
st.subheader(f"Sistem Deteksi Penyakit Daun Cabai ({len(CLASS_NAMES)} Kelas - MobileNetV2)")
st.info("📸 **Panduan Foto:** Unggah foto daun cabai. Sistem dilengkapi **Auto-Focus ROI** untuk memfokuskan deteksi pada area daun.")
st.divider()

tab_upload, tab_kamera = st.tabs(["📁 Unggah dari Galeri", "📷 Kamera Laptop"])
gambar_input = None

with tab_upload:
    file_upload = st.file_uploader("Unggah foto daun cabai (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if file_upload is not None:
        gambar_input = Image.open(file_upload)

with tab_kamera:
    foto_kamera = st.camera_input("Arahkan daun cabai ke kamera")
    if foto_kamera is not None:
        gambar_input = Image.open(foto_kamera)

if gambar_input is not None:
    # Terapkan Auto-Focus ke area daun
    gambar_fokus, terpotong = fokus_ke_daun(gambar_input)
    
    if terpotong:
        col_img1, col_img2 = st.columns(2)
        col_img1.image(gambar_input, caption="Citra Asli", use_container_width=True)
        col_img2.image(gambar_fokus, caption="Area Fokus Daun (Auto-ROI)", use_container_width=True)
    else:
        st.image(gambar_input, caption="Citra Daun Cabai yang Diuji", use_container_width=True)
    
    if st.button("🔍 Analisis Kondisi Daun", type="primary", use_container_width=True):
        valid, pesan = cek_kualitas_dan_daun(gambar_fokus)
        if not valid:
            st.warning(f"⚠️ Foto Ditolak: {pesan}")
        else:
            # Preprocessing WAJIB sama dengan MobileNetV2 saat training (-1 sampai 1)
            img_resized = gambar_fokus.convert("RGB").resize((224, 224))
            img_arr = np.array(img_resized, dtype=np.float32)
            img_arr = np.expand_dims(img_arr, axis=0)
            img_arr = preprocess_input(img_arr)
            
            pred = model.predict(img_arr, verbose=0)[0]
            idx = int(np.argmax(pred))
            conf = float(pred[idx]) * 100
            kelas = CLASS_NAMES[idx]
            
            if conf < 55.0:
                st.warning(f"⚠️ Objek Tidak Dikenali Secara Pasti (Keyakinan: {conf:.2f}%)")
                st.info("Pastikan foto yang diunggah adalah **daun cabai** dengan fokus jelas dan pencahayaan cukup.")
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