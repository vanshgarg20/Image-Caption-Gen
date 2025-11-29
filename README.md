# 📸 Smart Image Caption Generator

An AI-powered web application built using **Streamlit**, **Hugging Face Transformers**, and **Google Text-to-Speech (gTTS)** that automatically generates **natural English captions** and **audio narration** for any uploaded image — whether it’s a person, pet, landscape, or object.

This project combines **Computer Vision + Natural Language Processing** to interpret the image and describe it in human-like language.

---

## 🌟 Overview

The **Smart Image Caption Generator** is designed to help users automatically generate meaningful, human-quality captions for images. It’s especially useful for:

- 📱 **Social media creators** — write captions automatically for Instagram or LinkedIn posts  
- 🧑‍💻 **Developers** — add automatic image captioning to web or AI apps  
- 🧏‍♀️ **Accessibility** — generate *alt text* for visually impaired users  
- 🖼️ **Photographers / Designers** — tag or describe photos automatically  

It also converts the caption into **audio (speech)**, so users can listen to what the AI “sees.”

---

## 🚀 Features

| Feature | Description |
|----------|-------------|
| 🖼️ **Image Upload** | Upload JPG, JPEG, or PNG images easily |
| 🧠 **AI Caption Generation** | Uses pretrained vision-language models to describe the image |
| 🔊 **Audio Output (TTS)** | Converts generated captions into natural voice |
| 🏷️ **Automatic Hashtags** | Generates social-media-friendly hashtags |
| 🧾 **Download Option** | Download caption + hashtags as a `.txt` file |
| 🕒 **Caption History** | View previously generated captions in this session |
| 💻 **Cross-Platform UI** | Fully responsive on Desktop and Mobile |
| 🎨 **Modern Dark Theme** | Beautiful and minimal Streamlit-based UI |

---

## 🧠 How It Works (Architecture)

### 🔍 1. Image Input
User uploads an image using the drag-and-drop file uploader in Streamlit.

### 🧩 2. Feature Extraction
The image is preprocessed and passed through a pretrained **Vision Transformer (ViT)** or **BLIP Encoder** to extract visual embeddings (key features like shapes, colors, objects, etc.).

### 🗣️ 3. Caption Generation
The extracted features are fed into a **language decoder (GPT-2 / BLIP Decoder)** which generates a descriptive sentence about the image.

### 🔊 4. Text-to-Speech (gTTS)
The generated caption is converted into speech using **Google Text-to-Speech (gTTS)**.

### 🏷️ 5. Hashtag Generation
Important words from the caption are filtered (removing stopwords) and turned into hashtags.

### 💾 6. Output
The app displays:
- The image  
- Generated caption  
- Hashtags  
- Audio playback  
- Option to download as `.txt`

---

## 🧩 Models Used

### 🔹 **ViT-GPT2 (Vision Transformer + GPT-2)**
- Combines a vision encoder (ViT) and a language model (GPT-2)
- Converts visual embeddings into fluent English text
- Lightweight and fast, suitable for CPU use

### 🔹 **BLIP (Bootstrapped Language Image Pretraining)**
- Advanced multimodal model by Salesforce
- Produces more contextually accurate captions
- Used automatically if the environment supports it (GPU preferred)

---

## 🧠 AI Pipeline Summary

