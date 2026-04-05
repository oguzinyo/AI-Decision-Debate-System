# AI Decision Debate System — Walkthrough (Proje Dokümantasyonu)

Bu doküman, oluşturulan çoklu yapay zeka ajan sisteminin (AI Decision Debate System) arka planda nasıl çalıştığını, dosya mimarisini ve hangi teknolojileri kullandığını detaylı bir şekilde açıklamaktadır.

## Sistem Mimarisi ve İşleyiş (Nasıl Çalışır?)

Sistem, karar vermesi zor veya yoruma açık bir konuda (örn. "Yapay Zeka mühendislerinin mülakatlarına İK'ların girmesi doğru mu?") insan gibi tartışarak en sağlıklı ve objektif kararı üretmek üzere tasarlanmıştır. Bu işlem belirli bir boru hattı (pipeline) üzerinden gerçekleşir.

```mermaid
graph TD
    A[Kullanıcı Sorusu: Streamlit veya CLI] --> B[Router: Orkestratör]
    B --> C[Research Agent: Veri Toplama]
    
    C --> D[Debate Loop: Tartışma Başlar]
    D --> E[🟢 Pro Agent: Destekleyici]
    D --> F[🔴 Contra Agent: Eleştirel]
    E -. Argüman .- D
    F -. Karşı Argüman/Risk .- D
    D --> |3 Tur Sonunda| G[Transkript]

    G --> H[🔍 Evidence Verifier: Kanıt Doğrulama]
    H --> I[⚖️ Judge Agent: Karar ve Puanlama]
    I --> J[Nihai Rapor & Güven Skoru]
```

### Aşama 1: Router ve Research Agent (Veri Toplama)
*   **Router (`router/router.py`)**, projenin kalbidir. Sistemin hangi ajanı hangi sırayla çalıştıracağını kontrol eder.
*   Kullanıcı sorusu ilk olarak **Research Agent (`agents/research_agent.py`)**'a gider. 
*   Bu ajan, yerel PDF dokümanlarından (ChromaDB Vector Store) bilgi bulamazsa anında `DuckDuckGo` üzerinden internet araması yapar. Soru hakkında tarafsız genel gerçekleri (Fact) toplar.

### Aşama 2: Debate Loop (Münazara Döngüsü)
*   **Debate Loop (`debate_loop.py`)**: Research Agent'ın topladığı verileri alarak 3 turluk bir tartışma başlatır.
*   **Pro Agent (`pro_agent.py`)**: Gelen konuyu sürekli olarak savunur ve destekleyici argümanlar üretir.
*   **Contra Agent (`contra_agent.py`)**: Pro Agent'ın argümanlarını inceler, zayıf yanlarını eleştirir ve konuyla ilgili bağımsız riskler belirler.
*   Bu iki ajan *Argument Memory* dediğimiz bir hafıza kullanarak önceki turlarda söylenenleri tekrar etmez. Tüm bu konuşmalar bir **Debate Transcript** (Tartışma dökümü) olarak kaydedilir.

### Aşama 3: Evidence Verifier (Kanıt Doğrulama)
*   Tartışma bittiğinde tüm transkript **Evidence Verifier (`evidence_verifier.py`)** ajanına iletilir.
*   Bu sistem, tartışmada iki ajan tarafından ortaya atılan "Gerçekler ve Kanıtları" tek tek cımbızlayarak alır ve LLM'in mantık süzgecinden geçirir. Kaynaklara "Yüksek, Orta veya Düşük" güvenilirlik etiketi verir.

### Aşama 4: Judge Agent (Karar ve Puanlama)
*   Son olarak **Judge Agent (`judge_agent.py`)**, tartışmanın tamamını ve kanıt raporunu önüne koyarak okur.
*   Her bir argümana Mantık (Logic), Kanıt Kalitesi (Evidence) ve İkna Edicilik (Strength) üzerinden 10 puan üzerinden not verir.
*   En son bir "Nihai Karar" paragrafı, Destekle/Reddet tavsiyesi ve toplam Güven Skoru (Confidence Score) oluşturarak süreci tamamlar.

---

## Kullanılan Teknolojiler (Tech Stack)

Proje modern NLP (Doğal Dil İşleme) ve arayüz teknolojileri kullanılarak inşa edilmiştir:

1.  **Ollama & LLM (`gpt-oss:120b-cloud`)**
    *   Tüm zeka ve metin üretim işlemleri için arka planda yerel veya uzak olarak bağlı olan Ollama altyapısı kullanılır. Model `config.py` içerisinden kolayca değiştirilebilir.
2.  **LangChain (`langchain-ollama`, `langchain-core`)**
    *   Sistem promptlarının yönetimi, ajanların ardışık çalıştırılması ve LLM entegrasyonu standartlaştırmak için en popüler AI framework'ü olan LangChain tercih edilmiştir.
3.  **Pydantic (`models/__init__.py`)**
    *   Veri bütünlüğü çok önemlidir. Ajanların ürettiği tüm JSON çıktıları Pydantic modelleri ile Python objelerine map edilir. Tip güvenliği (Type Safety) garanti altına alınır.
4.  **DuckDuckGo Search (`duckduckgo-search`)**
    *   Research Agent'ın anlık internet verisine ulaşarak halüsinasyonu asgari düzeye indirmesini sağlayan API'siz web scraping kütüphanesidir.
5.  **Robust JSON Parser (`json_repair.py`)**
    *   LLM'lerin doğası gereği hatalı (bozuk parantezli, vb.) JSON çıktıları vermesine karşı geliştirilen defansif bir regex ve stack parser modülüdür.
6.  **Streamlit (`app.py`)**
    *   Web arayüzünü oluşturmak için kullanılmıştır (`streamlit run app.py`). Kullanıcıya tartışmayı ajan kartlarıyla izleme, Expanders (Açılır kutular) ile kanıt ve araştırma dosyalarını görüntüleme imkanı verir. Özel CSS kodlarıyla karanlık/aydınlık (dark/light) moda tam uyumlu bir görsellik kazandırılmıştır.

## Proje Dizini Özeti

*   `app.py` -> Streamlit Web Arayüzü (Ana giriş noktası 1)
*   `main.py` -> Komut Satırı Arayüzü (CLI - Ana giriş noktası 2)
*   `config.py` -> LLM ve Sistem konfigürasyonları
*   `prompts.py` -> Ajanların İngilizce görev/davranış talimatları
*   `json_repair.py` -> LLM çıktı tamir motoru
*   `agents/research_agent.py` -> İnternet ve PDF veri toplayıcısı
*   `router/router.py` -> Tüm sistemi çalıştıran ana motor
