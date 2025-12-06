"""
Streamlit App for PAUIS Demo
Replicates the behavior of demo_interactive.py with a simple web UI.
"""

import os
import tempfile
from typing import Optional, Dict

import numpy as np
import streamlit as st

from demo_pauis import PAUISDemo


@st.cache_resource
def get_demo():
    """Create and cache a single PAUISDemo instance."""
    return PAUISDemo()


def save_uploaded_file(uploaded_file, suffix: str) -> Optional[str]:
    """Save an uploaded file to a temporary location and return the path."""
    if uploaded_file is None:
        return None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            return tmp.name
    except Exception:
        return None


def show_header():
    st.title("PAUIS Interactive Demonstration")
    st.write("This app demonstrates how PAUIS behaves under missing modalities "
             "for different multimodal datasets.")


def mmimdb_page(demo: PAUISDemo):
    st.subheader("MM-IMDb – Genre Classification (Image + Text)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Poster Image (optional)**")
        img_file = st.file_uploader("Upload movie poster", type=["jpg", "jpeg", "png"], key="mmimdb_image")
    with col2:
        st.markdown("**Plot Text (optional)**")
        text_input = st.text_area("Enter movie plot", height=150, key="mmimdb_text")

    if st.button("Run MM-IMDb Demo"):
        image_path = save_uploaded_file(img_file, suffix=".jpg") if img_file else None
        text = text_input.strip() if text_input.strip() else None

        with st.spinner("Running PAUIS prediction..."):
            preds, unc = demo.mmimdb_predict(image_path, text)

        missing = []
        if image_path is None:
            missing.append("Image")
        if text is None:
            missing.append("Text")

        st.markdown("### Results")
        st.write(f"**Missing Modalities**: {', '.join(missing) if missing else 'None'}")
        st.write(f"**Uncertainty**: {unc:.4f} "
                 f"({ 'LOW' if unc < 0.3 else 'MEDIUM' if unc < 0.6 else 'HIGH'})")

        # Top genres
        sorted_genres = sorted(preds.items(), key=lambda x: x[1], reverse=True)
        top_genres = sorted_genres[:5]

        st.markdown("**Top Predicted Genres**")
        if top_genres:
            labels = [g for g, _ in top_genres]
            values = [float(p) for _, p in top_genres]
            st.bar_chart({"Probability": values}, x=labels)
        else:
            st.write("No genres predicted.")

        # Explanation
        st.markdown("### Explanation")
        if missing:
            st.write(f"- Missing modalities: {', '.join(missing)}")
            st.write("- Uncertainty is higher because PAUIS relies on imputation for missing parts.")
        else:
            st.write("- All modalities present → low uncertainty and more reliable predictions.")


def avmnist_page(demo: PAUISDemo):
    st.subheader("avMNIST – Digit Classification (Image + Audio)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Digit Image (optional)**")
        img_file = st.file_uploader("Upload digit image", type=["jpg", "jpeg", "png"], key="avmnist_image")
    with col2:
        st.markdown("**Audio (optional)**")
        audio_file = st.file_uploader("Upload digit audio", type=["wav", "mp3"], key="avmnist_audio")

    if st.button("Run avMNIST Demo"):
        image_path = save_uploaded_file(img_file, suffix=".jpg") if img_file else None
        # For the current demo, audio path is only used to indicate presence/absence
        audio_path = "audio_present.wav" if audio_file is not None else None

        with st.spinner("Running PAUIS prediction..."):
            pred_digit, unc = demo.avmnist_predict(image_path, audio_path)

        missing = []
        if image_path is None:
            missing.append("Image")
        if audio_path is None:
            missing.append("Audio")

        st.markdown("### Results")
        st.write(f"**Predicted Digit**: {pred_digit}")
        st.write(f"**Missing Modalities**: {', '.join(missing) if missing else 'None'}")
        st.write(f"**Uncertainty**: {unc:.4f} "
                 f"({ 'LOW' if unc < 0.3 else 'MEDIUM' if unc < 0.6 else 'HIGH'})")
        st.write(f"**Confidence (approx.)**: {1 - unc:.4f}")

        st.markdown("### Explanation")
        if missing:
            st.write(f"- Missing: {', '.join(missing)}")
            st.write("- Model uses available modality and imputes the missing one.")
            st.write("- Uncertainty reflects confidence in the imputed features.")
        else:
            st.write("- Both image and audio present → lower uncertainty.")


def brats_page(demo: PAUISDemo):
    st.subheader("BraTS2018 – Brain Tumor Segmentation (MRI Sequences)")
    st.write("Upload any subset of MRI sequences; PAUIS will simulate segmentation and uncertainty.")

    cols = st.columns(4)
    seq_names = ["T1", "T1CE", "T2", "FLAIR"]
    uploads: Dict[str, Optional[str]] = {}

    for col, seq in zip(cols, seq_names):
        with col:
            st.markdown(f"**{seq}**")
            file = st.file_uploader(f"Upload {seq}", type=["nii", "nii.gz"], key=f"brats_{seq}")
            # For this demo, only presence/absence matters
            uploads[seq] = "present" if file is not None else None

    if st.button("Run BraTS Demo"):
        # Map to the keys expected by brats_predict
        mri_sequences = {
            "T1": uploads["T1"],
            "T1CE": uploads["T1CE"],
            "T2": uploads["T2"],
            "FLAIR": uploads["FLAIR"],
        }

        with st.spinner("Running PAUIS segmentation demo..."):
            preds, unc, unc_map = demo.brats_predict(mri_sequences)

        missing = [k for k, v in mri_sequences.items() if v is None]

        st.markdown("### Results")
        st.write(f"**Missing Sequences**: {', '.join(missing) if missing else 'None'}")
        st.write(f"**Dice Score (simulated)**: {preds['dice_score']:.4f}")
        st.write(f"**Uncertainty**: {unc:.4f} "
                 f"({ 'LOW' if unc < 0.3 else 'MEDIUM' if unc < 0.6 else 'HIGH'})")

        st.markdown("**Uncertainty Map Statistics (simulated)**")
        st.write(f"- Mean: {float(unc_map.mean()):.4f}")
        st.write(f"- Max: {float(unc_map.max()):.4f}")
        st.write(f"- Min: {float(unc_map.min()):.4f}")

        st.markdown("### Explanation")
        if missing:
            st.write(f"- Missing sequences: {', '.join(missing)}")
            st.write("- Dice score decreases and uncertainty increases when sequences are missing.")
            st.write("- Uncertainty map highlights regions where the model is less confident.")
        else:
            st.write("- All MRI sequences present → higher Dice score and lower uncertainty.")


def quick_demo_page(demo: PAUISDemo):
    st.subheader("Quick Demo – All Datasets (Simulated)")
    st.write("Runs simulated scenarios to illustrate how uncertainty increases when modalities are missing.")

    if st.button("Run Quick Demo"):
        # MM-IMDb
        st.markdown("### MM-IMDb: Complete vs Missing")
        _, unc_text_only = demo.mmimdb_predict(None, "Action movie with thrilling scenes...")
        _, unc_both_missing = demo.mmimdb_predict(None, None)
        st.write(f"- Text Only Uncertainty: {unc_text_only:.4f}")
        st.write(f"- Both Missing Uncertainty: {unc_both_missing:.4f} "
                 f"(Δ {unc_both_missing - unc_text_only:.4f})")

        # avMNIST (use fixed uncertainties for clarity)
        st.markdown("### avMNIST: Complete vs Missing (Simulated)")
        unc_complete = 0.15
        unc_missing_audio = 0.45
        st.write(f"- Complete (Image + Audio) Uncertainty: {unc_complete:.4f}")
        st.write(f"- Missing Audio Uncertainty: {unc_missing_audio:.4f} "
                 f"(Δ {unc_missing_audio - unc_complete:.4f})")

        # BraTS
        st.markdown("### BraTS2018: Complete vs Missing")
        seqs_complete = {"T1": "t1.nii", "T1CE": "t1ce.nii", "T2": "t2.nii", "FLAIR": "flair.nii"}
        seqs_missing = {"T1": "t1.nii", "T1CE": None, "T2": "t2.nii", "FLAIR": "flair.nii"}
        preds1, unc1, _ = demo.brats_predict(seqs_complete)
        preds2, unc2, _ = demo.brats_predict(seqs_missing)
        st.write(f"- Complete: Dice={preds1['dice_score']:.4f}, Uncertainty={unc1:.4f}")
        st.write(f"- Missing T1CE: Dice={preds2['dice_score']:.4f}, Uncertainty={unc2:.4f} "
                 f"(Δ {unc2 - unc1:.4f})")

        st.success("Key Observation: Uncertainty consistently increases when modalities are missing.")


def main():
    demo = get_demo()
    show_header()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["MM-IMDb (Image + Text)", "avMNIST (Image + Audio)", "BraTS2018 (MRI)", "Quick Demo"]
    )

    with tab1:
        mmimdb_page(demo)
    with tab2:
        avmnist_page(demo)
    with tab3:
        brats_page(demo)
    with tab4:
        quick_demo_page(demo)


if __name__ == "__main__":
    main()


