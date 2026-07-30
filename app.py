import os
import tempfile

import streamlit as st

from gtts import gTTS

from streamlit_mic_recorder import (
    mic_recorder
)

from faster_whisper import WhisperModel

from services.translation_service import (
    AfricanMultilingualTranslator
)


# =============================================================
# PAGE CONFIGURATION
# =============================================================

st.set_page_config(
    page_title="African Multilingual AI",
    page_icon="🌍",
    layout="wide"
)


# =============================================================
# CUSTOM CSS
# =============================================================

st.markdown(
    """
    <style>

    .main-title {

        font-size: 42px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;

    }

    .subtitle {

        text-align: center;
        font-size: 18px;
        color: #777;

    }

    .translation-box {

        padding: 25px;
        border-radius: 15px;
        border: 1px solid #dddddd;
        background-color: rgba(255,255,255,0.05);

        font-size: 20px;
        line-height: 1.6;

    }

    .speech-box {

        padding: 20px;
        border-radius: 15px;
        border: 1px solid #dddddd;
        margin-top: 15px;

    }

    </style>
    """,
    unsafe_allow_html=True
)


# =============================================================
# TITLE
# =============================================================

st.markdown(
    '<div class="main-title">'
    '🌍 African Multilingual Pretrained Language Model'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Text • Speech • Live Microphone • Translation • Voice Output'
    '</div>',
    unsafe_allow_html=True
)


st.divider()


# =============================================================
# LOAD TRANSLATION MODEL
# =============================================================

@st.cache_resource
def load_translator():

    return AfricanMultilingualTranslator()


translator = load_translator()


# =============================================================
# LOAD SPEECH-TO-TEXT MODEL
# =============================================================

@st.cache_resource
def load_speech_model():

    speech_model = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )

    return speech_model


# =============================================================
# SIDEBAR
# =============================================================

st.sidebar.title(
    "🌍 Language Settings"
)


language_pair = st.sidebar.selectbox(
    "Select Translation Direction",
    [
        "Yoruba → English",
        "English → Hausa",
        "Swahili → English"
    ]
)


input_mode = st.sidebar.radio(
    "Select Input Method",
    [
        "⌨️ Text Input",
        "🎤 Live Microphone",
        "📁 Upload Audio"
    ]
)


# =============================================================
# DETERMINE SOURCE LANGUAGE
# =============================================================

if language_pair == "Yoruba → English":

    source_language = "yo"

    target_language = "en"

    source_language_name = "Yoruba"

    target_language_name = "English"


elif language_pair == "English → Hausa":

    source_language = "en"

    target_language = "ha"

    source_language_name = "English"

    target_language_name = "Hausa"


elif language_pair == "Swahili → English":

    source_language = "sw"

    target_language = "en"

    source_language_name = "Swahili"

    target_language_name = "English"


# =============================================================
# MAIN INTERFACE
# =============================================================

st.subheader(
    f"🔄 {language_pair}"
)


# =============================================================
# SESSION STATE
# =============================================================

if "recognized_text" not in st.session_state:

    st.session_state.recognized_text = ""


if "translation_result" not in st.session_state:

    st.session_state.translation_result = ""


if "audio_file" not in st.session_state:

    st.session_state.audio_file = None


# =============================================================
# TEXT INPUT MODE
# =============================================================

if input_mode == "⌨️ Text Input":

    st.subheader(
        f"⌨️ Enter {source_language_name} Text"
    )

    input_text = st.text_area(
        "Input Text",
        height=200,
        placeholder=(
            f"Type your {source_language_name} "
            "sentence here..."
        )
    )

    translate_button = st.button(
        "🚀 Translate Text",
        use_container_width=True
    )


# =============================================================
# LIVE MICROPHONE MODE
# =============================================================

elif input_mode == "🎤 Live Microphone":

    st.subheader(
        "🎤 Record Your Voice"
    )

    st.info(
        "Click the microphone button and speak clearly."
    )

    audio_recording = mic_recorder(
        start_prompt="🎤 Start Recording",
        stop_prompt="⏹️ Stop Recording",
        just_once=False,
        use_container_width=True,
        format="wav",
        key="live_microphone"
    )

    translate_button = False

    if audio_recording is not None:

        st.success(
            "Audio recorded successfully."
        )

        audio_bytes = (
            audio_recording["bytes"]
        )

        st.audio(
            audio_bytes,
            format="audio/wav"
        )

        if st.button(
            "📝 Convert Speech to Text",
            use_container_width=True
        ):

            with st.spinner(
                "Recognizing speech..."
            ):

                try:

                    speech_model = (
                        load_speech_model()
                    )

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".wav"
                    ) as temp_audio:

                        temp_audio.write(
                            audio_bytes
                        )

                        temp_audio_path = (
                            temp_audio.name
                        )

                    segments, info = (
                        speech_model.transcribe(
                            temp_audio_path,
                            language=source_language
                        )
                    )

                    recognized_text = " ".join(
                        segment.text
                        for segment in segments
                    )

                    st.session_state.recognized_text = (
                        recognized_text.strip()
                    )

                    os.remove(
                        temp_audio_path
                    )

                    st.success(
                        "Speech recognized successfully."
                    )

                except Exception as error:

                    st.error(
                        f"Speech recognition error: {error}"
                    )


# =============================================================
# AUDIO UPLOAD MODE
# =============================================================

else:

    st.subheader(
        "📁 Upload Audio File"
    )

    uploaded_audio = st.file_uploader(
        "Upload your audio",
        type=[
            "wav",
            "mp3",
            "m4a",
            "ogg",
            "flac"
        ]
    )

    translate_button = False

    if uploaded_audio is not None:

        st.audio(
            uploaded_audio
        )

        if st.button(
            "📝 Convert Audio to Text",
            use_container_width=True
        ):

            with st.spinner(
                "Recognizing speech from audio..."
            ):

                try:

                    speech_model = (
                        load_speech_model()
                    )

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".wav"
                    ) as temp_audio:

                        temp_audio.write(
                            uploaded_audio.read()
                        )

                        temp_audio_path = (
                            temp_audio.name
                        )

                    segments, info = (
                        speech_model.transcribe(
                            temp_audio_path,
                            language=source_language
                        )
                    )

                    recognized_text = " ".join(
                        segment.text
                        for segment in segments
                    )

                    st.session_state.recognized_text = (
                        recognized_text.strip()
                    )

                    os.remove(
                        temp_audio_path
                    )

                    st.success(
                        "Audio converted to text successfully."
                    )

                except Exception as error:

                    st.error(
                        f"Audio recognition error: {error}"
                    )


# =============================================================
# DISPLAY RECOGNIZED SPEECH
# =============================================================

if st.session_state.recognized_text:

    st.divider()

    st.subheader(
        f"📝 Recognized {source_language_name} Text"
    )

    st.text_area(
        "Speech-to-Text Result",
        value=st.session_state.recognized_text,
        height=150,
        key="recognized_text_display"
    )


# =============================================================
# TRANSLATE RECOGNIZED TEXT
# =============================================================

if input_mode == "🎤 Live Microphone":

    if st.session_state.recognized_text:

        if st.button(
            "🌍 Translate Recognized Speech",
            use_container_width=True
        ):

            with st.spinner(
                "Generating translation..."
            ):

                try:

                    result = translator.translate(
                        language_pair,
                        st.session_state.recognized_text
                    )

                    st.session_state.translation_result = (
                        result
                    )

                    st.success(
                        "Translation completed successfully."
                    )

                except Exception as error:

                    st.error(
                        f"Translation error: {error}"
                    )


elif input_mode == "📁 Upload Audio":

    if st.session_state.recognized_text:

        if st.button(
            "🌍 Translate Recognized Speech",
            use_container_width=True
        ):

            with st.spinner(
                "Generating translation..."
            ):

                try:

                    result = translator.translate(
                        language_pair,
                        st.session_state.recognized_text
                    )

                    st.session_state.translation_result = (
                        result
                    )

                    st.success(
                        "Translation completed successfully."
                    )

                except Exception as error:

                    st.error(
                        f"Translation error: {error}"
                    )


# =============================================================
# TEXT TRANSLATION
# =============================================================

if input_mode == "⌨️ Text Input":

    if translate_button:

        if input_text.strip() == "":

            st.warning(
                "Please enter text to translate."
            )

        else:

            with st.spinner(
                "Loading pretrained model and generating translation..."
            ):

                try:

                    result = translator.translate(
                        language_pair,
                        input_text
                    )

                    st.session_state.translation_result = (
                        result
                    )

                    st.success(
                        "Translation completed successfully."
                    )

                except Exception as error:

                    st.error(
                        f"Translation error: {error}"
                    )


# =============================================================
# DISPLAY TRANSLATION RESULT
# =============================================================

if st.session_state.translation_result:

    st.divider()

    st.subheader(
        f"🌍 {target_language_name} Translation"
    )

    st.markdown(
        f"""
        <div class="translation-box">

        {st.session_state.translation_result}

        </div>
        """,
        unsafe_allow_html=True
    )


# =============================================================
# TEXT-TO-SPEECH
# =============================================================

if st.session_state.translation_result:

    st.subheader(
        "🔊 Listen to Translation"
    )

    if st.button(
        "🔊 Generate Voice Output",
        use_container_width=True
    ):

        with st.spinner(
            "Generating speech..."
        ):

            try:

                tts_language = target_language

                tts = gTTS(
                    text=(
                        st.session_state
                        .translation_result
                    ),
                    lang=tts_language,
                    slow=False
                )

                audio_path = (
                    "translation_output.mp3"
                )

                tts.save(
                    audio_path
                )

                st.audio(
                    audio_path,
                    format="audio/mp3"
                )

                st.success(
                    "Voice output generated successfully."
                )

            except Exception as error:

                st.error(
                    f"Text-to-speech error: {error}"
                )


# =============================================================
# COMPLETE PIPELINE
# =============================================================

st.divider()

st.subheader(
    "🔄 Complete Speech Translation Pipeline"
)

pipeline_col1, pipeline_col2, pipeline_col3, pipeline_col4 = (
    st.columns(4)
)


with pipeline_col1:

    st.info(
        """
        🎤

        **Speech Input**

        Live microphone or
        uploaded audio
        """
    )


with pipeline_col2:

    st.info(
        """
        📝

        **Speech Recognition**

        Audio converted
        to text
        """
    )


with pipeline_col3:

    st.info(
        """
        🌍

        **Translation**

        Pretrained African
        language model
        """
    )


with pipeline_col4:

    st.info(
        """
        🔊

        **Speech Output**

        Translated text
        converted to speech
        """
    )


# =============================================================
# MODEL INFORMATION
# =============================================================

st.divider()

st.subheader(
    "📚 Pretrained Models Used"
)

col1, col2, col3 = st.columns(3)


with col1:

    st.info(
        """
        **Yoruba → English**

        Translation Model:

        CTranslate2

        Speech Recognition:

        Whisper
        """
    )


with col2:

    st.info(
        """
        **English → Hausa**

        Translation Model:

        Transformers

        Speech Recognition:

        Whisper
        """
    )


with col3:

    st.info(
        """
        **Swahili → English**

        Translation Model:

        Transformers

        Speech Recognition:

        Whisper
        """
    )