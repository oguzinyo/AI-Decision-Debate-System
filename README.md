# ⚖️ AI Decision Debate System

Çoklu yapay zeka ajanlarının bir konu üzerinde münazara yaparak, kanıt doğrulamalı ve puanlamalı bir nihai karar ürettiği karar destek sistemi.

## 🏗️ Sistem Mimarisi

```mermaid
graph TD
    A[Kullanıcı Sorusu] --> B[Router - Orkestratör]
    B --> C[📚 Research Agent]
    C --> D[⚔️ Debate Loop - 3 Tur]
    D --> E[🟢 Pro Agent]
    D --> F[🔴 Contra Agent]
    E -. Argüman .-> D
    F -. Karşı Argüman .-> D
    D --> G[Tartışma Transkripti]
    G --> H[🔍 Evidence Verifier]
    H --> I[⚖️ Judge Agent]
    I --> J[Nihai Karar & Güven Skoru]
```

### Ajanlar

| Ajan | Rol | Varsayılan Model |
|------|-----|------------------|
| 📚 **Research Agent** | Konu hakkında internet ve PDF'lerden veri toplar | `gemma3:12b` |
| 🟢 **Pro Agent** | Konuyu destekleyici argümanlar üretir | `mistral-large-3:675b-cloud` |
| 🔴 **Contra Agent** | Argümanları eleştirir, riskler belirler | `gpt-oss:120b-cloud` |
| 🔍 **Evidence Verifier** | Kanıtların güvenilirliğini değerlendirir | `gemma3:12b` |
| ⚖️ **Judge Agent** | Argümanları puanlar ve nihai kararı verir | `gpt-oss:120b-cloud` |

## 🚀 Kurulum

### Gereksinimler

- Python 3.10+
- [Ollama](https://ollama.com/) kurulu ve çalışıyor olmalı

### Adımlar

```bash
# 1. Repo'yu klonla
git clone https://github.com/<oguzinyo>/AI-Decision-Debate-System.git
cd AI-Decision-Debate-System

# 2. Sanal ortam oluştur ve aktifleştir
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Bağımlılıkları yükle
pip install -r requirements.txt

# 4. Ollama modellerini çek (örnek)
ollama pull gemma3:12b
```

### (İsteğe Bağlı) PDF Veritabanı

RAG (Retrieval-Augmented Generation) özelliğini kullanmak için `data/pdfs/` klasörüne PDF dosyaları ekleyebilirsiniz. Sistem, araştırma aşamasında bu dosyalardan otomatik olarak bilgi çekecektir.

## 💻 Kullanım

### Web Arayüzü (Streamlit)

```bash
streamlit run app.py
```

### Komut Satırı (CLI)

```bash
python main.py
```

## 📁 Proje Yapısı

```
├── app.py                  # Streamlit Web Arayüzü
├── main.py                 # CLI Arayüzü
├── config.py               # LLM ve sistem konfigürasyonları
├── prompts.py              # Ajan sistem promptları
├── json_repair.py          # LLM JSON çıktı tamircisi
├── pro_agent.py            # Destekleyici argüman ajanı
├── contra_agent.py         # Eleştiri ve karşı argüman ajanı
├── evidence_verifier.py    # Kanıt doğrulama ajanı
├── judge_agent.py          # Yargıç ve puanlama ajanı
├── debate_loop.py          # Çok turlu tartışma döngüsü
├── agents/
│   └── research_agent.py   # İnternet + PDF araştırma ajanı
├── models/
│   ├── __init__.py         # Pydantic veri modelleri
│   └── debate_state.py     # Tartışma durumu
├── router/
│   └── router.py           # Pipeline orkestratörü
├── retrieval/
│   ├── pdf_loader.py       # PDF okuyucu
│   ├── chunker.py          # Metin parçalayıcı
│   ├── embeddings.py       # Ollama embedding servisi
│   ├── vector_store.py     # ChromaDB vektör deposu
│   └── retriever.py        # Benzerlik araması
└── data/
    ├── pdfs/               # RAG için PDF dokümanlar (gitignore)
    └── chroma/             # ChromaDB veritabanı (gitignore)
```

## 🛠️ Kullanılan Teknolojiler

- **LLM Backend:** [Ollama](https://ollama.com/)
- **LLM Framework:** [LangChain](https://www.langchain.com/)
- **Data Validation:** [Pydantic](https://docs.pydantic.dev/)
- **Vector Store:** [ChromaDB](https://www.trychroma.com/)
- **Web UI:** [Streamlit](https://streamlit.io/)
- **Web Search:** [DuckDuckGo Search](https://pypi.org/project/duckduckgo-search/)

## 📄 Lisans

Bu proje eğitim amaçlı geliştirilmiştir.
