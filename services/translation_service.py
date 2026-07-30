import os
import torch
import sentencepiece as spm
import ctranslate2

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)


class AfricanMultilingualTranslator:

    def __init__(self):

        # =========================================================
        # DEVICE CONFIGURATION
        # =========================================================

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Using device: {self.device}")

        # =========================================================
        # MODEL IDENTIFIERS
        # =========================================================

        self.yoruba_model_id = (
            "lingvanex/yoruba-to-english-translation"
        )

        self.hausa_model_id = (
            "dammyogt/english-to-hausa-translation"
        )

        self.swahili_model_id = (
            "Bildad/Swahili-English_Translation"
        )

        # =========================================================
        # LOCAL MODEL DIRECTORIES
        # =========================================================

        self.local_model_dir = "models"

        os.makedirs(
            self.local_model_dir,
            exist_ok=True
        )

        # =========================================================
        # MODEL OBJECTS
        # =========================================================

        self.yoruba_translator = None
        self.yoruba_source_tokenizer = None
        self.yoruba_target_tokenizer = None

        self.hausa_tokenizer = None
        self.hausa_model = None

        self.swahili_tokenizer = None
        self.swahili_model = None

    # =============================================================
    # LOAD YORUBA → ENGLISH MODEL
    # =============================================================

    def load_yoruba_model(self):

        if self.yoruba_translator is not None:
            return

        print("Loading Yoruba → English model...")

        model_path = os.path.join(
            self.local_model_dir,
            "yoruba_to_english"
        )

        # ---------------------------------------------------------
        # Download model from Hugging Face if not available locally
        # ---------------------------------------------------------

        if not os.path.exists(model_path):

            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=self.yoruba_model_id,
                local_dir=model_path
            )

        # ---------------------------------------------------------
        # Load CTranslate2 model
        # ---------------------------------------------------------

        self.yoruba_translator = ctranslate2.Translator(
            model_path,
            device="cuda" if self.device == "cuda" else "cpu",
            compute_type="int8"
        )

        # ---------------------------------------------------------
        # Load SentencePiece tokenizers
        # ---------------------------------------------------------

        self.yoruba_source_tokenizer = spm.SentencePieceProcessor(
            os.path.join(
                model_path,
                "yo.spm.model"
            )
        )

        self.yoruba_target_tokenizer = spm.SentencePieceProcessor(
            os.path.join(
                model_path,
                "en.spm.model"
            )
        )

        print("Yoruba model loaded successfully.")

    # =============================================================
    # YORUBA → ENGLISH TRANSLATION
    # =============================================================

    def translate_yoruba_to_english(
        self,
        text
    ):

        self.load_yoruba_model()

        # Tokenize Yoruba sentence
        input_tokens = (
            self.yoruba_source_tokenizer
            .EncodeAsPieces(text)
        )

        # Generate translation
        results = self.yoruba_translator.translate_batch(
            [input_tokens],
            beam_size=4,
            max_decoding_length=256
        )

        output_tokens = (
            results[0]
            .hypotheses[0]
        )

        # Decode English output
        translation = (
            self.yoruba_target_tokenizer
            .DecodePieces(output_tokens)
        )

        return translation

    # =============================================================
    # LOAD ENGLISH → HAUSA MODEL
    # =============================================================

    def load_hausa_model(self):

        if self.hausa_model is not None:
            return

        print("Loading English → Hausa model...")

        model_path = os.path.join(
            self.local_model_dir,
            "english_to_hausa"
        )

        # ---------------------------------------------------------
        # Download model once
        # ---------------------------------------------------------

        if not os.path.exists(model_path):

            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=self.hausa_model_id,
                local_dir=model_path
            )

        # ---------------------------------------------------------
        # Load tokenizer
        # ---------------------------------------------------------

        self.hausa_tokenizer = (
            AutoTokenizer.from_pretrained(
                model_path
            )
        )

        # ---------------------------------------------------------
        # Load sequence-to-sequence model
        # ---------------------------------------------------------

        self.hausa_model = (
            AutoModelForSeq2SeqLM
            .from_pretrained(model_path)
            .to(self.device)
        )

        self.hausa_model.eval()

        print("Hausa model loaded successfully.")

    # =============================================================
    # ENGLISH → HAUSA TRANSLATION
    # =============================================================

    def translate_english_to_hausa(
    self,
    text
    ):

        self.load_hausa_model()

        # =========================================================
        # ENSURE INPUT IS A VALID STRING
        # =========================================================

        if text is None:

            raise ValueError(
                "Input text cannot be None."
            )

        # Convert all input types to a plain Python string
        text = str(text).strip()

        if not text:

            raise ValueError(
                "Input text is empty."
            )

        print(
            "Hausa input:",
            repr(text)
        )

        print(
            "Hausa input type:",
            type(text)
        )

        # =========================================================
        # TOKENIZATION
        # =========================================================

        inputs = self.hausa_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        # =========================================================
        # MOVE INPUT TO DEVICE
        # =========================================================

        inputs = {

            key: value.to(self.device)

            for key, value in inputs.items()

        }

        # =========================================================
        # GENERATE HAUSA TRANSLATION
        # =========================================================

        with torch.no_grad():

            generated_tokens = (
                self.hausa_model.generate(
                    **inputs,
                    max_length=256,
                    num_beams=4,
                    early_stopping=True
                )
            )

        # =========================================================
        # DECODE RESULT
        # =========================================================

        translation = (
            self.hausa_tokenizer.decode(
                generated_tokens[0],
                skip_special_tokens=True
            )
        )

        return str(
            translation
        ).strip()
        translation = (
            self.hausa_tokenizer
            .decode(
                generated_tokens[0],
                skip_special_tokens=True
            )
        )

        return translation

    # =============================================================
    # LOAD SWAHILI → ENGLISH MODEL
    # =============================================================

    def load_swahili_model(self):

        if self.swahili_model is not None:
            return

        print("Loading Swahili → English model...")

        model_path = os.path.join(
            self.local_model_dir,
            "swahili_to_english"
        )

        # ---------------------------------------------------------
        # Download model once
        # ---------------------------------------------------------

        if not os.path.exists(model_path):

            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=self.swahili_model_id,
                local_dir=model_path
            )

        # ---------------------------------------------------------
        # Load tokenizer
        # ---------------------------------------------------------

        self.swahili_tokenizer = (
            AutoTokenizer.from_pretrained(
                model_path
            )
        )

        # ---------------------------------------------------------
        # Load model
        # ---------------------------------------------------------

        self.swahili_model = (
            AutoModelForSeq2SeqLM
            .from_pretrained(model_path)
            .to(self.device)
        )

        self.swahili_model.eval()

        print("Swahili model loaded successfully.")

    # =============================================================
    # SWAHILI → ENGLISH TRANSLATION
    # =============================================================

    def translate_swahili_to_english(
        self,
        text
    ):

        self.load_swahili_model()

        inputs = self.swahili_tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            generated_tokens = (
                self.swahili_model.generate(
                    **inputs,
                    max_length=256,
                    num_beams=4,
                    early_stopping=True
                )
            )

        translation = (
            self.swahili_tokenizer
            .decode(
                generated_tokens[0],
                skip_special_tokens=True
            )
        )

        return translation

    # =============================================================
    # GENERAL TRANSLATION FUNCTION
    # =============================================================

    def translate(
    self,
    language_pair,
    text
    ):

        # Always force the input to a normal string
        if text is None:

            raise ValueError(
                "Text input is None."
            )

        text = str(text).strip()

        if not text:

            raise ValueError(
                "Text input is empty."
            )

        if language_pair == "Yoruba → English":

            return self.translate_yoruba_to_english(
                text
            )

        elif language_pair == "English → Hausa":

            return self.translate_english_to_hausa(
                text
            )

        elif language_pair == "Swahili → English":

            return self.translate_swahili_to_english(
                text
            )

        else:

            return "Unsupported language pair."