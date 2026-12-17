import streamlit as st
from model_loader import (
    create_overlay,
    load_metrics,
    load_model,
    load_threshold,
    predict,
    read_image,
)

POSITIVE_COLOR = "#B4411F"
NEGATIVE_COLOR = "#1F6F8B"


@st.cache_resource(show_spinner="Memuat model...")
def get_model():
    return load_model()


@st.cache_data(show_spinner="Menganalisis citra...")
def get_prediction(file_name, file_bytes, method):
    image = read_image(file_name, file_bytes)
    score, heatmap = predict(get_model(), image, method)
    return image, score, heatmap


def format_number(value):
    return f"{value:.3f}".replace(".", ",")


def show_score_bar(score, threshold, color):
    """Menampilkan skor dari 0 sampai 1 dengan garis penanda threshold."""
    st.html(
        f"""
        <div style="position: relative; height: 52px; margin-top: 6px">
            <div style="height: 14px; background: #DCE5E9">
                <div style="width: {score:.1%}; height: 14px; background: {color}">
                </div>
            </div>
            <div style="position: absolute; left: {threshold:.1%}; top: -5px;
                        width: 2px; height: 24px; background: #16262E"></div>
            <div style="position: absolute; left: {threshold:.1%}; top: 22px;
                        transform: translateX(-50%); font-size: 14px">
                batas {format_number(threshold)}
            </div>
        </div>
        """
    )


def show_result(score, threshold, metrics):
    precision = round(metrics["Precision"] * 100)
    missed = round((1 - metrics["Recall"]) * 100)

    if score >= threshold:
        st.subheader(":material/warning: Terindikasi pneumonia")
        st.write(f"Skor **{format_number(score)}**, di atas batas model.")
        show_score_bar(score, threshold, POSITIVE_COLOR)
        st.write(
            f"Hasil ini perlu diperiksa dokter. Pada data test, hanya {precision} "
            "dari 100 citra yang ditandai model benar-benar pneumonia."
        )
    else:
        st.subheader(":material/check_circle: Tidak terindikasi pneumonia")
        st.write(f"Skor **{format_number(score)}**, di bawah batas model.")
        show_score_bar(score, threshold, NEGATIVE_COLOR)
        st.write(
            f"Hasil ini tidak menjamin paru sehat. Pada data test, {missed} dari "
            "100 pasien pneumonia terlewat oleh model."
        )


def show_heatmap_legend():
    st.html(
        """
        <div style="display: flex; align-items: center; gap: 10px; font-size: 14px">
            <span>Pengaruh rendah</span>
            <div style="flex: 1; height: 10px; background: linear-gradient(to right,
                        #000004, #420A68, #932667, #DD513A, #FCA50A, #FCFFA4)"></div>
            <span>Pengaruh tinggi</span>
        </div>
        """
    )


st.set_page_config(
    page_title="Deteksi Pneumonia",
    page_icon=":material/pulmonology:",
    layout="wide",
)

st.title("Deteksi Pneumonia dari X-Ray Dada")
st.write(
    "Unggah satu foto X-ray dada tampak depan. Aplikasi menghitung skor pneumonia "
    "dan menunjukkan area citra yang paling memengaruhi skor tersebut."
)

threshold = load_threshold()
metrics = load_metrics()
control_column, image_column = st.columns([1, 2], gap="large")

with control_column:
    uploaded_file = st.file_uploader(
        "Foto X-ray dada (PNG, JPG, atau DICOM)", type=["png", "jpg", "jpeg", "dcm"]
    )
    result_container = st.container()

    if uploaded_file:
        method = st.segmented_control(
            "Metode heatmap",
            ["Grad-CAM", "Grad-CAM++"],
            default="Grad-CAM",
            required=True,
        )
        opacity = st.slider("Ketebalan heatmap (%)", 0, 100, 40, step=10) / 100

if uploaded_file:
    try:
        image, score, heatmap = get_prediction(
            uploaded_file.name, uploaded_file.getvalue(), method
        )
    except Exception as error:
        result_container.error(
            "File tidak bisa dibaca. Coba simpan ulang fotonya sebagai PNG atau JPG, "
            f"lalu unggah lagi. Detail: {error}"
        )
        st.stop()

    with result_container:
        show_result(score, threshold, metrics)

    with image_column:
        original_column, heatmap_column = st.columns(2)
        original_column.image(image, caption="X-ray asli", width="stretch")
        heatmap_column.image(
            create_overlay(image, heatmap, opacity),
            caption=f"Heatmap {method}",
            width="stretch",
        )
        show_heatmap_legend()
        if score < threshold:
            st.info(
                "Skor citra ini di bawah batas, jadi area terang pada heatmap belum "
                "tentu pneumonia. Warna terang selalu muncul, juga pada paru sehat."
            )
else:
    image_column.info("X-ray dan heatmap akan tampil di sini setelah foto diunggah.")

with st.expander("Cara membaca hasil"):
    st.markdown(
        f"""
- **Skor** bernilai 0 sampai 1. Semakin tinggi skor, semakin mirip citra itu dengan
  kasus pneumonia yang dipelajari model. Skor bukan persentase peluang sakit.
- **Batas {format_number(threshold)}** dipilih supaya sedikit pasien pneumonia yang
  terlewat. Akibatnya, sebagian citra tanpa pneumonia ikut ditandai.
- **Heatmap** menunjukkan bagian citra yang paling menaikkan skor, bukan batas pasti
  area pneumonia. Warnanya relatif terhadap citra itu sendiri, jadi area terang selalu
  muncul, juga pada paru sehat.
"""
    )

with st.expander("Tentang model"):
    st.write(
        "DenseNet121 yang dilatih ulang dengan dataset RSNA Pneumonia Detection "
        "Challenge. Nilai berikut berasal dari 4.003 citra test yang tidak dipakai "
        "saat training."
    )
    for column, name in zip(
        st.columns(4), ["AUROC", "Recall", "Specificity", "Precision"]
    ):
        column.metric(name, format_number(metrics[name]))

st.caption(
    "Aplikasi ini dibuat untuk pembelajaran dan tidak menggantikan diagnosis dokter."
)
