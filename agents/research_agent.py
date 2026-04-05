"""PDF-based and LLM-fallback Research Agent for the AI Decision Debate System.

When ChromaDB/PDFs are available, uses retrieval-augmented generation.
When not available, falls back to pure LLM knowledge for research.
"""

from typing import Any, TypedDict
from json_repair import parse_llm_json
from duckduckgo_search import DDGS

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from config import (
    OLLAMA_MODELS,
    OLLAMA_BASE_URL,
    LLM_TEMPERATURE,
    RETRIEVAL_TOP_K,
)
from models import ResearchInput
from prompts import RESEARCH_AGENT_SYSTEM_PROMPT


class ResearchAgent:
    """Research Agent that produces topic summaries and key facts.

    Tries retrieval-augmented generation first (ChromaDB + PDFs).
    Falls back to pure LLM knowledge if no retriever is available.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: str = OLLAMA_BASE_URL,
        temperature: float = LLM_TEMPERATURE,
        retriever=None,
    ) -> None:
        self.model_name = model_name or OLLAMA_MODELS["research"]
        self.retriever = retriever
        self.llm = ChatOllama(
            model=self.model_name,
            temperature=temperature,
            base_url=base_url,
            format="json",
        )

        # Try to initialize retriever if not provided
        if self.retriever is None:
            try:
                from retrieval.retriever import ChromaRetriever
                self.retriever = ChromaRetriever()
            except Exception:
                self.retriever = None

    def run(self, question: str, top_k: int = RETRIEVAL_TOP_K) -> ResearchInput:
        """Research the topic and produce structured output.

        Args:
            question: The user's question to research.
            top_k: Number of retrieval results for RAG mode.

        Returns:
            A ResearchInput with topic_summary and facts.
        """
        cleaned = question.strip()
        if not cleaned:
            return ResearchInput(
                topic_summary="Geçerli bir soru sağlanmadı.",
                facts=["Araştırma yapılamadı."],
            )

        # Try retrieval-augmented generation first (PDFs)
        context_text = ""
        source_types = []
        
        if self.retriever is not None:
            try:
                results = self.retriever.retrieve(cleaned, top_k=top_k)
                if results and len(results) > 0:
                    blocks = []
                    for i, r in enumerate(results, 1):
                        doc = r.get("document", "Bilinmiyor")
                        text = r.get("text", "")
                        blocks.append(f"[Yerel Veritabanı Kaynağı {i} ({doc})]\n{text}")
                    context_text += "\n\n".join(blocks) + "\n\n"
                    source_types.append("Yerel Veritabanı")
            except Exception:
                pass
                
        # Also always try Web Search using DuckDuckGo to fuse knowledge
        try:
            with DDGS() as ddgs:
                search_results = list(ddgs.text(cleaned, max_results=5))
                
            if search_results:
                blocks = []
                for i, res in enumerate(search_results, 1):
                    title = res.get("title", "")
                    body = res.get("body", "")
                    href = res.get("href", "")
                    blocks.append(f"[Web Sonucu {i} ({title})]\n{body}\nURL: {href}")
                context_text += "\n\n".join(blocks)
                source_types.append("Canlı Web Araması")
        except Exception as e:
            print(f"Web search failed: {e}")
            pass

        # Build prompt
        if context_text.strip():
            sources_str = " ve ".join(source_types)
            human_content = (
                f"## Araştırma Sorusu\n{cleaned}\n\n"
                f"## Melez (Hibrid) Araştırma Bağlamı ({sources_str})\n"
                f"{context_text.strip()}\n\n"
                "Görev: Yukarıdaki sağlanan bilgi havuzunu (hem yerel hem web) harmanlayarak soruyla ilgili "
                "kapsamlı bir konu özeti ve en az 5 temel gerçek/veri üret. Gerçekleri yazarken kaynakları ve oranları (varsa) mutlaka belirt.\n"
                "Önemli: Cevabını BÜTÜNÜYLE Türkçe yaz.\n"
                "Çıktını sadece JSON formatında ver."
            )
        else:
            # Pure LLM fallback — no PDFs and no Web Search
            human_content = (
                f"## Soru\n{cleaned}\n\n"
                "Bu soru hakkında genel bilgini kullanarak araştırma yap.\n"
                "Konu özeti ve en az 5 temel gerçek/bilgi üret.\n"
                "Tüm içeriği Türkçe yaz.\n"
                "JSON formatında yanıt ver."
            )

        messages = [
            SystemMessage(content=RESEARCH_AGENT_SYSTEM_PROMPT),
            HumanMessage(content=human_content),
        ]

        response = self.llm.invoke(messages)

        try:
            raw_json = parse_llm_json(response.content)
        except ValueError:
            return ResearchInput(
                topic_summary=f"{cleaned} konusu hakkında araştırma.",
                facts=["LLM yanıtı ayrıştırılamadı."],
            )

        # Extract and validate
        topic_summary = raw_json.get("topic_summary", "")
        if not topic_summary:
            topic_summary = f"{cleaned} konusu hakkında araştırma özeti."

        facts = raw_json.get("facts", raw_json.get("key_facts", []))
        if not isinstance(facts, list) or len(facts) == 0:
            facts = ["Temel gerçekler üretilemedi."]

        # Clean facts
        clean_facts = [str(f).strip() for f in facts if str(f).strip()]
        if not clean_facts:
            clean_facts = ["Temel gerçekler üretilemedi."]

        return ResearchInput(
            topic_summary=topic_summary,
            facts=clean_facts,
        )

    def __repr__(self) -> str:
        mode = "RAG" if self.retriever else "LLM-only"
        return f"ResearchAgent(model={self.model_name!r}, mode={mode})"
