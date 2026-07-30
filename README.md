# Implementation of an African Audio-based Multi-lingual Pretrained Large Language Model

## 📖 Overview

This repository contains the implementation of our final-year Computer Science project titled **"Implementation of an African Audio-based Multi-lingual Pretrained Large Language Model."**

The project focuses on multilingual speech translation by enabling users to translate spoken audio between selected African languages and English using pretrained machine learning models.
## 👥 Project Team

This project was developed as a final-year Computer Science group project by:

- Oluranti Dolapo Emmanuel
- Fuad Moyosore Salawu
- Suleiman Aliameen Aremu
- Adebayo Fatiah Oyindamola
- Akinola Kolawole Emmanuel
- Adeboye Taiwo Anthony

## ✨ Features

- Speech-to-Text processing
- Audio translation between supported languages
- English ↔ African language translation
- Simple Python application
- Modular translation service

## 🌍 Supported Languages

- English
- Hausa
- Yoruba
- Swahili

## 🛠️ Technologies Used

- Python
- Transformers
- PyTorch
- Streamlit
- Faster-Whisper
- NumPy
- Pandas
- NLTK

## 📂 Project Structure

```
african-audio-multilingual-llm/
│
├── app.py
├── requirements.txt
├── services/
│   └── translation_service.py
├── models/        (Not included in this repository)
└── README.md
```

## ⚠️ Model Files

The pretrained model files are **not included** in this repository because they exceed GitHub's file size limits.

Download the required pretrained models separately and place them inside the `models/` directory before running the application.

Expected folder structure:

```
models/
├── english_to_hausa/
├── swahili_to_english/
└── yoruba_to_english/
```

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/defimanu3l/african-audio-multilingual-llm.git
```

Move into the project directory:

```bash
cd african-audio-multilingual-llm
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Running the Project

Start the application using:

```bash
streamlit run app.py
```

# 💡 Future Improvements

- Support more African languages
- Real-time speech translation
- Speech-to-Speech translation
- Improved translation accuracy
- Mobile application support
- Cloud deployment
- User authentication
- Translation history
- Offline model support
- Fine-tuned African language models

# 📚 Research Contribution

This project demonstrates the application of pretrained multilingual transformer models to improve communication across African languages through speech translation.

The work contributes toward the growing field of multilingual Natural Language Processing (NLP) for low-resource African languages.

---

# 🙏 Acknowledgements

Special thanks to:

- Hugging Face
- PyTorch
- Streamlit
- Faster-Whisper
- The open-source AI community
- My project supervisor
- Department of Computer Science, Kwara State University

---

## 👨‍💻 Author

   ## 👥 Project Team

   This project was developed as a final-year Computer Science group project by a team of six students.

   ### Repository Maintainer

   **Oluranti Dolapo Emmanuel (Manuel)**

   GitHub: https://github.com/defimanu3l

## License

## 📄 Academic Notice

This repository contains the implementation of a final-year Computer Science group project and is shared for academic and educational purposes.