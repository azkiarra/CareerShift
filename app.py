from pathlib import Path
import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from preprocessing import clean_inputs

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="CareerShift | Prediksi Pindah Kerja",
    page_icon="🧭",
    layout="wide"
)

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
div[data-testid="stMetric"] {background: #f1f6f5; border: 1px solid #dde8e6;
    padding: 15px 17px; border-radius: 12px;}
div[data-testid="stMetricLabel"] {color: #355657;}
div[data-testid="stMetricValue"] {color: #153f43;}
h1 {letter-spacing: -0.045em;}
h2, h3 {letter-spacing: -0.02em;}
div[data-testid="stForm"] {border: 1px solid #dae5e2; border-radius: 14px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "best_model.joblib")


@st.cache_data
def load_data():
    with open(ROOT / "model_metadata.json", encoding="utf-8") as file:
        metadata = json.load(file)

    comparison = pd.read_csv(ROOT / "model_comparison.csv")
    importance = pd.read_csv(ROOT / "feature_importance.csv")
    return metadata, comparison, importance


try:
    model = load_model()
    metadata, comparison, importance = load_data()
except (OSError, ValueError, ImportError, AttributeError) as error:
    st.error("Model atau file pendukung gagal dimuat. Pastikan seluruh file project berada dalam satu folder dan versi library sesuai requirements.txt.")
    st.code(str(error))
    st.stop()

FEATURES = metadata["features"]
NUMERIC = metadata["numerical_features"]
CATEGORICAL = metadata["categorical_features"]
MODEL_NAME = metadata["model_name"]
N_TEST = metadata.get("n_test", 4993)

# Parameter dibaca dari pipeline yang benar-benar digunakan untuk prediksi.
estimator = model.named_steps["model"]
model_params = estimator.get_params()
sampler = model.named_steps.get("oversampling")
sampling_name = (
    "Random Oversampling"
    if type(sampler).__name__ == "RandomOverSampler"
    else "Tanpa oversampling"
)

LABELS = {
    "kode_kota": "Kode kota",
    "indeks_pembangunan_kota": "Indeks pembangunan kota",
    "jenis_kelamin": "Jenis kelamin",
    "pengalaman_relevan": "Pengalaman kerja relevan",
    "status_kuliah": "Status kuliah",
    "pendidikan": "Pendidikan terakhir",
    "jurusan": "Bidang pendidikan",
    "lama_pengalaman_thn": "Lama pengalaman kerja (tahun)",
    "ukuran_perusahaan": "Ukuran perusahaan (karyawan)",
    "tipe_perusahaan": "Tipe perusahaan",
    "jeda_pindah_kerja_thn": "Jeda perpindahan kerja (tahun)",
    "jam_pelatihan": "Jam pelatihan",
    "sumber_info": "Sumber informasi pelatihan",
    "skor_tes_awal": "Skor tes awal",
    "jumlah_modul_selesai": "Jumlah modul selesai",
    "skor_kepuasan_kerja": "Skor kepuasan kerja",
    "persentase_kenaikan_gaji": "Kenaikan gaji (%)",
    "jarak_rumah_ke_kantor_km": "Jarak rumah ke kantor (km)",
    "kegiatan_ekstrakurikuler": "Kegiatan ekstrakurikuler",
    "akses_lamaran_linkedin": "Frekuensi akses lamaran LinkedIn",
    "estimasi_gaji_bulanan_juta": "Estimasi gaji bulanan (juta Rp)",
    "sertifikasi_it": "Sertifikasi IT"
}

GROUPS = [
    ("Profil dan lokasi", [
        "kode_kota", "indeks_pembangunan_kota", "jenis_kelamin",
        "pendidikan", "jurusan", "status_kuliah"
    ]),
    ("Pengalaman dan kondisi kerja", [
        "pengalaman_relevan", "lama_pengalaman_thn",
        "ukuran_perusahaan", "tipe_perusahaan", "jeda_pindah_kerja_thn",
        "jarak_rumah_ke_kantor_km", "estimasi_gaji_bulanan_juta",
        "persentase_kenaikan_gaji", "skor_kepuasan_kerja",
        "akses_lamaran_linkedin"
    ]),
    ("Aktivitas dan pelatihan", [
        "jam_pelatihan", "skor_tes_awal", "jumlah_modul_selesai",
        "sumber_info", "kegiatan_ekstrakurikuler", "sertifikasi_it"
    ])
]

DEFAULTS = {
    "kode_kota": "k103",
    "jenis_kelamin": None,
    "pengalaman_relevan": "ada",
    "status_kuliah": "tidak kuliah",
    "pendidikan": "s1",
    "jurusan": "stem",
    "lama_pengalaman_thn": "5",
    "ukuran_perusahaan": "50-99",
    "tipe_perusahaan": "swasta (pt)",
    "jeda_pindah_kerja_thn": "1",
    "sumber_info": "linkedin",
    "kegiatan_ekstrakurikuler": "tidak ada",
    "akses_lamaran_linkedin": "kadang",
    "sertifikasi_it": "tidak ada"
}

HELP = {
    "kode_kota": "Gunakan kode kota yang tercatat pada dataset. Nama kota tidak tersedia dalam metadata.",
    "indeks_pembangunan_kota": "Indeks dalam rentang 0–1; nilai yang ditampilkan dibatasi pada rentang data latih.",
    "jenis_kelamin": "Opsional. Jangan gunakan hasil model untuk menilai atau menyeleksi individu di dunia nyata.",
    "skor_kepuasan_kerja": "Gunakan skala yang sama dengan dataset (rentang yang teramati 30–90).",
    "akses_lamaran_linkedin": "Informasi ini harus sudah tersedia ketika prediksi dilakukan.",
    "skor_tes_awal": "Masukkan skor dengan skala asli dataset.",
    "sertifikasi_it": "Nama pilihan mengikuti kategori yang tersedia pada dataset."
}


def category_label(value):
    if value is None:
        return "Tidak diketahui (imputasi)"
    if value in {"s1", "s2", "s3", "sd", "sma", "stem", "lsm"}:
        return value.upper()
    if value.startswith("k") and value[1:].isdigit():
        return value.upper()
    return value[:1].upper() + value[1:]


def input_widget(feature):
    if feature in CATEGORICAL:
        options = [None] + metadata["categorical_options"][feature]

        if feature == "kode_kota":
            options = [None] + sorted(options[1:], key=lambda x: int(x[1:]))

        default = DEFAULTS.get(feature)
        idx = options.index(default) if default in options else 0

        return st.selectbox(
            LABELS[feature], options, index=idx,
            format_func=category_label, help=HELP.get(feature),
            key=feature
        )

    stats = metadata["numerical_stats"][feature]
    minimum, maximum, median = (
        stats["min"], stats["max"], stats["median"]
    )

    if feature in {"jam_pelatihan", "jumlah_modul_selesai"}:
        return st.number_input(
            LABELS[feature],
            min_value=int(minimum), max_value=int(maximum),
            value=int(round(median)), step=1,
            help=HELP.get(feature), key=feature
        )

    # Presisi mengikuti karakteristik nilai pada dataset
    precision = 3 if feature == "indeks_pembangunan_kota" else 2
    return st.number_input(
        LABELS[feature],
        min_value=float(minimum), max_value=float(maximum),
        value=float(round(median, precision)),
        step=10 ** (-precision),
        format=f"%.{precision}f",
        help=HELP.get(feature), key=feature
    )


def predict_profile(values):
    # Susun 22 fitur sesuai urutan model dan gunakan cleaning yang sama
    raw = pd.DataFrame([values], columns=FEATURES)
    cleaned = clean_inputs(raw, NUMERIC, CATEGORICAL)

    prediction = int(model.predict(cleaned)[0])
    probabilities = model.predict_proba(cleaned)[0]
    index_positive = list(model.classes_).index(1)

    return prediction, float(probabilities[index_positive])


st.title("CareerShift")
st.markdown("**Prediksi Keinginan Pindah Kerja Peserta Pelatihan**")
st.caption(f"UAS Bengkel Koding Data Science · {MODEL_NAME} dengan hyperparameter tuning")

# Metrik dihitung dari data uji, bukan dari masukan form
performance = metadata["performance"]
metrics = st.columns(4)
for col, key, label in zip(
    metrics,
    ["Accuracy", "Precision", "Recall", "F1-score"],
    ["Akurasi", "Precision", "Recall", "F1-score"]
):
    col.metric(label, f"{performance[key]:.2%}")

st.caption(
    f"F1-score cross-validation: {metadata['best_cv_f1']:.4f} · "
    f"{N_TEST:,} observasi data uji · {len(FEATURES)} fitur."
    .replace(",", ".")
)
st.info("Demonstrasi akademik menggunakan data latihan. Jangan memasukkan data pribadi yang dapat mengidentifikasi orang atau menggunakan hasil ini untuk keputusan rekrutmen, promosi, maupun pemutusan hubungan kerja.")

tab_predict, tab_evaluation, tab_importance = st.tabs([
    "Prediksi peserta", "Evaluasi model", "Faktor prediksi"
])

with tab_predict:
    st.subheader("Masukkan profil peserta")
    st.caption("Nilai awal di bawah merupakan contoh ilustratif dan median data latih, bukan profil peserta sungguhan. Kategori tidak diketahui dapat diproses dengan imputasi.")

    form_col, result_col = st.columns([3, 2], gap="large")

    with form_col:
        with st.form("prediction_form"):
            values = {}

            for title, group in GROUPS:
                st.markdown(f"#### {title}")
                cols = st.columns(2)
                for i, feature in enumerate(group):
                    with cols[i % 2]:
                        values[feature] = input_widget(feature)

            submitted = st.form_submit_button(
                "Prediksi keinginan pindah kerja",
                type="primary", width="stretch"
            )

        if submitted:
            try:
                prediction, score = predict_profile(values)
                st.session_state["result"] = {
                    "prediction": prediction, "score": score,
                    "missing": sum(value is None for value in values.values())
                }
            except (ValueError, TypeError, AttributeError) as error:
                st.error(f"Prediksi tidak dapat diproses: {error}")

    with result_col:
        with st.container(border=True):
            st.subheader("Hasil prediksi")
            result = st.session_state.get("result")

            if result is None:
                st.markdown("Isi form dan tekan tombol prediksi untuk menampilkan hasil.")
            else:
                if result["prediction"] == 1:
                    st.warning("Kelas 1 — Ingin pindah kerja")
                else:
                    st.success("Kelas 0 — Tidak ingin pindah kerja")

                score = result["score"]
                st.metric("Skor model kelas 1", f"{score:.2%}")
                st.progress(score)
                st.caption(f"Skor kelas 0: {1 - score:.2%}")

                if result["missing"]:
                    st.caption(f"{result['missing']} kategori tidak diketahui ditangani melalui imputasi.")

                st.caption("Hasil dari pengiriman form terakhir. Skor merupakan keluaran probabilitas model yang belum dikalibrasi dan bukan kepastian kejadian pada individu.")

        with st.container(border=True):
            st.subheader("Model yang digunakan")
            st.write(f"{MODEL_NAME} + preprocessing + {sampling_name}")
            if MODEL_NAME == "Random Forest":
                depth = model_params.get("max_depth")
                depth_label = "Tidak dibatasi (None)" if depth is None else str(depth)
                st.write(f"Kedalaman maksimum: {depth_label}")
                st.write(f"Minimum sampel pada leaf: {model_params['min_samples_leaf']}")
            st.caption("Dipilih berdasarkan F1-score cross-validation tertinggi dari model hasil tuning.")

with tab_evaluation:
    st.subheader("Perbandingan sembilan model")
    metric = st.selectbox(
        "Metrik yang ditampilkan",
        ["F1-score", "Accuracy", "Precision", "Recall"],
        key="comparison_metric"
    )

    chart = alt.Chart(comparison).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Skenario:N",
        y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[0, 1]), title=metric),
        color=alt.Color(
            "Skenario:N",
            scale=alt.Scale(
                domain=["Direct", "Preprocessing", "Tuning"],
                range=["#8ca3bd", "#e6a44c", "#16847a"]
            ),
            legend=alt.Legend(title="Skenario")
        ),
        tooltip=["Model", "Skenario", alt.Tooltip(metric, format=".4f")]
    ).properties(height=340)
    st.altair_chart(chart, width="stretch")

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.4f}", "Precision": "{:.4f}",
            "Recall": "{:.4f}", "F1-score": "{:.4f}"
        }), hide_index=True, width="stretch"
    )

    st.markdown("**Alasan pemilihan model**")
    cv_score = f"{metadata['best_cv_f1']:.4f}".replace(".", ",")
    st.write(
        f"{MODEL_NAME} hasil tuning dipilih berdasarkan F1-score cross-validation "
        f"tertinggi di antara model hasil optimasi, yaitu {cv_score}. "
        "Model direct memiliki skor uji lebih tinggi, tetapi masih menggunakan fitur "
        "yang berpotensi menyebabkan data leakage seperti status pengajuan resign. "
        "Perubahan performa tidak dapat dikaitkan hanya dengan satu langkah preprocessing."
    )

with tab_importance:
    st.subheader("Fitur yang digunakan oleh model")
    st.caption("Permutation Importance · rata-rata penurunan F1-score pada data uji setelah nilai fitur diacak")

    top = importance.head(15).copy()
    top["Nama fitur"] = top["Fitur"].map(LABELS).fillna(top["Fitur"])

    chart = alt.Chart(top).mark_bar(cornerRadiusEnd=4, color="#16847a").encode(
        y=alt.Y("Nama fitur:N", sort="-x", title=None),
        x=alt.X("Importance:Q", title="Rata-rata penurunan F1-score"),
        tooltip=[
            "Nama fitur",
            alt.Tooltip("Importance", title="Importance", format=".4f"),
            alt.Tooltip("Std", title="Standar deviasi", format=".4f")
        ]
    ).properties(height=420)
    st.altair_chart(chart, width="stretch")

    top_two = importance.nlargest(2, "Importance")["Fitur"].map(LABELS).tolist()
    st.write(f"{' dan '.join(top_two)} merupakan dua fitur dengan importance tertinggi. "
             "Informasi tersebut harus sudah diketahui ketika prediksi dilakukan.")
    st.caption("Importance menggambarkan kontribusi fitur pada performa prediksi, bukan persentase pengaruh atau hubungan sebab-akibat. Fitur yang saling berkorelasi dapat memengaruhi hasil interpretasi.")

    with st.expander("Lihat tabel lengkap feature importance"):
        st.dataframe(
            importance.style.format({"Importance": "{:.4f}", "Std": "{:.4f}"}),
            hide_index=True, width="stretch"
        )
