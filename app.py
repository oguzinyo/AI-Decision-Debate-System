import streamlit as st
import time

from config import DEBATE_MAX_ROUNDS, OLLAMA_AVAILABLE_MODELS, OLLAMA_MODELS
from router.router import DebateRouter
from models import ProAgentOutput, ContraAgentOutput
from agents.research_agent import ResearchAgent
from pro_agent import ProAgent
from contra_agent import ContraAgent
from evidence_verifier import EvidenceVerifier
from judge_agent import JudgeAgent

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="AI Decision Debate System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1.5rem;
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .phase-header {
        padding: 0.5rem 1rem;
        background-color: #f0f2f6;
        border-left: 5px solid #2a5298;
        border-radius: 5px;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        color: #1e1e1e;
    }
    .pro-box {
        background-color: #e8f5e9;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 5px solid #4caf50;
        margin-bottom: 1rem;
        color: #1e1e1e;
    }
    .contra-box {
        background-color: #ffebee;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 5px solid #f44336;
        margin-bottom: 1rem;
        color: #1e1e1e;
    }
    .judge-box {
        background-color: #fff3e0;
        padding: 1.5rem;
        border-radius: 8px;
        border: 2px solid #ff9800;
        margin-top: 2rem;
        color: #1e1e1e;
    }
</style>
""", unsafe_allow_html=True)

# ── Session State Initialization ─────────────────────────────
if "debate_state" not in st.session_state:
    st.session_state.debate_state = None
if "is_running" not in st.session_state:
    st.session_state.is_running = False

# ── UI Callbacks for Router ──────────────────────────────────
# Instead of printing to console, we update Streamlit containers
class StreamlitCallbacks:
    def __init__(self, main_container):
        self.main_container = main_container
        
    def on_phase(self, phase: str):
        labels = {
            "research": "📚 Araştırma Aşaması (Research Agent)",
            "debate": f"⚔️ Tartışma Aşaması (Pro & Contra | {DEBATE_MAX_ROUNDS} Tur)",
            "evidence": "🔍 Kanıt Doğrulama (Evidence Verifier)",
            "judge": "⚖️ Karar Aşaması (Judge Agent)",
        }
        title = labels.get(phase, phase)
        with self.main_container:
            st.markdown(f'<div class="phase-header"><h3>{title}</h3></div>', unsafe_allow_html=True)
            self.current_expander = st.container()

    def on_round(self, round_num: int, pro: ProAgentOutput, contra: ContraAgentOutput):
        with self.main_container:
            st.markdown(f"#### 🆚 Tur {round_num}")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown('<div class="pro-box">', unsafe_allow_html=True)
                st.markdown("### 🟢 PRO AGENT")
                for i, arg in enumerate(pro.arguments, 1):
                    st.markdown(f"**✅ {arg.title}**")
                    st.write(arg.explanation)
                    if arg.supporting_facts:
                        for fact in arg.supporting_facts:
                            st.caption(f"📎 {fact}")
                st.markdown("---")
                st.info(f"**Özet:** {pro.summary}")
                st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                st.markdown('<div class="contra-box">', unsafe_allow_html=True)
                st.markdown("### 🔴 CONTRA AGENT")
                for i, ca in enumerate(contra.counter_arguments, 1):
                    st.markdown(f"**❌ Karşı Argüman → {ca.target_argument}**")
                    st.write(ca.criticism)
                    if ca.evidence:
                        for ev in ca.evidence:
                            st.caption(f"📎 {ev}")
                            
                if contra.risks:
                    st.markdown("---")
                    st.markdown("**⚠️ Belirlenen Riskler:**")
                    for risk in contra.risks:
                        icon = {"LOW": "🟡", "MEDIUM": "🟠", "HIGH": "🔴"}.get(risk.severity, "⚪")
                        st.markdown(f"{icon} **[{risk.severity}] {risk.title}**: {risk.description}")
                        
                st.markdown("---")
                st.error(f"**Özet:** {contra.summary}")
                st.markdown('</div>', unsafe_allow_html=True)

# ── Format Display Helpers ───────────────────────────────────
def display_research(state):
    research = state.research
    if not research:
        return
        
    with st.expander("📚 Araştırma Raporu (Genişletmek İçin Tıkla)", expanded=True):
        st.info(f"**Konu Özeti:**\n\n{research.topic_summary}")
        if research.facts:
            st.markdown("### 💡 Temel Gerçekler & Araştırma Verileri")
            for fact in research.facts:
                st.markdown(f"- {fact}")

def display_evidence(state):
    report = state.evidence_report
    if not report:
        return
        
    with st.expander("🔍 Kanıt Doğrulama Raporu (Genişletmek İçin Tıkla)", expanded=True):
        for i, vc in enumerate(report.verified_claims, 1):
            conf_icon = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(vc.confidence, "⚪")
            st.markdown(f"#### {i}. İddia: {vc.claim}")
            st.markdown(f"**Kaynak Türü:** {vc.evidence_source}")
            st.markdown(f"**Güven Derecesi:** {conf_icon} **{vc.confidence}**")
            st.divider()

def display_judge(state):
    decision = state.judge_decision
    if not decision:
        return

    st.markdown('<div class="judge-box">', unsafe_allow_html=True)
    st.markdown("<h2 style='text-align: center;'>⚖️ NİHAİ KARAR RAPORU</h2>", unsafe_allow_html=True)
    
    rec_color = {
        "Destekle": "green",
        "Reddet": "red",
        "Belirsiz": "orange",
    }.get(decision.recommendation, "grey")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(f"### Karar:\n**{decision.final_decision}**")
    with col2:
        st.markdown(f"<h3 style='text-align:center;'>Öneri</h3><h4 style='text-align:center; color:{rec_color};'>{decision.recommendation}</h4>", unsafe_allow_html=True)
        st.metric(label="Güven Skoru", value=f"%{decision.confidence_score}")

    st.markdown("### 📝 Karar Gerekçeleri:")
    for reason in decision.reasoning:
        st.markdown(f"- {reason}")
        
    # Argument Scores
    if decision.pro_scores or decision.contra_scores:
        st.markdown("### 📊 Argüman Puanlamaları (Mantık / Kanıt / Güç)")
        score_col1, score_col2 = st.columns(2)
        
        with score_col1:
            st.markdown("#### 🟢 PRO Skorları")
            for sa in decision.pro_scores:
                s = sa.score
                avg = round((s.logical_consistency + s.evidence_quality + s.argument_strength) / 3, 1)
                st.caption(f"**{sa.argument_text}** (Ort: {avg})\n\n[M: {s.logical_consistency}/10 | K: {s.evidence_quality}/10 | G: {s.argument_strength}/10]")
                
        with score_col2:
            st.markdown("#### 🔴 CONTRA Skorları")
            for sa in decision.contra_scores:
                s = sa.score
                avg = round((s.logical_consistency + s.evidence_quality + s.argument_strength) / 3, 1)
                st.caption(f"**{sa.argument_text}** (Ort: {avg})\n\n[M: {s.logical_consistency}/10 | K: {s.evidence_quality}/10 | G: {s.argument_strength}/10]")

    st.markdown('</div>', unsafe_allow_html=True)

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/8636/8636611.png", width=100) # Simple AI judge icon
    st.title("Sistem Ayarları")
    st.markdown("---")
    
    st.markdown("### 🧠 Ajan Model Seçimi")
    with st.expander("Modelleri Özelleştir", expanded=True):
        st.caption("Her bir ajan için farklı zeka seçebilirsiniz.")
        research_model = st.selectbox("📚 Research Agent", OLLAMA_AVAILABLE_MODELS, index=OLLAMA_AVAILABLE_MODELS.index(OLLAMA_MODELS["research"]))
        pro_model = st.selectbox("🟢 Pro Agent", OLLAMA_AVAILABLE_MODELS, index=OLLAMA_AVAILABLE_MODELS.index(OLLAMA_MODELS["pro"]))
        contra_model = st.selectbox("🔴 Contra Agent", OLLAMA_AVAILABLE_MODELS, index=OLLAMA_AVAILABLE_MODELS.index(OLLAMA_MODELS["contra"]))
        evidence_model = st.selectbox("🔍 Evidence Verifier", OLLAMA_AVAILABLE_MODELS, index=OLLAMA_AVAILABLE_MODELS.index(OLLAMA_MODELS["evidence"]))
        judge_model = st.selectbox("⚖️ Judge Agent", OLLAMA_AVAILABLE_MODELS, index=OLLAMA_AVAILABLE_MODELS.index(OLLAMA_MODELS["judge"]))
        
    st.markdown("---")
    st.info(f"Tartışma Turu: {DEBATE_MAX_ROUNDS}")
    
    st.markdown("### Ajan Rollere Genel Bakış")
    st.markdown("**📚 Araştırma:** Konu hakkında veri toplar.")
    st.markdown("**🟢 Pro:** Fikri destekleyici argüman üretir.")
    st.markdown("**🔴 Contra:** Eleştirir ve argüman çürütür.")
    st.markdown("**🔍 Kanıt:** Transkriptteki verileri inceler.")
    st.markdown("**⚖️ Yargıç:** Argümanları notlar, karar verir.")

# ── Main Application ─────────────────────────────────────────
st.markdown('<div class="main-header"><h1>🤖 AI Decision Debate System</h1><p>Çoklu AI Agent Tartışma ve Karar Platformu</p></div>', unsafe_allow_html=True)

# Soru Girişi
question = st.text_input("💬 Üzerinde tartışılacak konuyu veya soruyu girin:", 
                        placeholder="Örn: Yapay zeka mühendislerinin mülakatlarına İK'ların girmesi doğru mu?",
                        disabled=st.session_state.is_running)

if st.button("🚀 Tartışmayı Başlat", type="primary", disabled=st.session_state.is_running or not question):
    st.session_state.is_running = True
    st.session_state.debate_state = None
    
    # Create empty containers to hold the UI
    progress_bar = st.progress(0)
    status_text = st.empty()
    main_feed = st.container()
    
    try:
        # Initialise Models explicitly so the Router uses the user selections
        status_text.info("Ajan zekaları seçilen modellerle ayaklandırılıyor...")
        
        research_agent = ResearchAgent(model_name=research_model)
        pro_agent = ProAgent(model_name=pro_model)
        contra_agent = ContraAgent(model_name=contra_model)
        ev_verifier = EvidenceVerifier(model_name=evidence_model)
        judge_agent = JudgeAgent(model_name=judge_model)
        
        # Initialise Router
        status_text.info("Sistem ajanları başlatılıyor...")
        router = DebateRouter(
            research_agent=research_agent,
            pro_agent=pro_agent,
            contra_agent=contra_agent,
            evidence_verifier=ev_verifier,
            judge_agent=judge_agent
        )
        callbacks = StreamlitCallbacks(main_feed)
        
        # Override the on_phase and on_round to update Streamlit
        def streamlit_on_phase(phase: str):
            callbacks.on_phase(phase)
            # Update Progress Bar
            progress_map = {"research": 10, "debate": 30, "evidence": 70, "judge": 90}
            progress_bar.progress(progress_map.get(phase, 50))
            
            status_map = {
                "research": "Araştırma yapılıyor...",
                "debate": "Ajanlar argümanları sunarak tartışıyor...",
                "evidence": "Sunulan kanıtların doğruluğu kontrol ediliyor...",
                "judge": "Sonuçlar analiz ediliyor ve karar yazılıyor..."
            }
            status_text.info(status_map.get(phase, "İşleniyor..."))
            
        def streamlit_on_round(round_num: int, pro: ProAgentOutput, contra: ContraAgentOutput):
            callbacks.on_round(round_num, pro, contra)

        # Start routing
        state = router.route(
            question=question,
            on_phase=streamlit_on_phase,
            on_round=streamlit_on_round
        )
        
        progress_bar.progress(100)
        status_text.success("✅ Tartışma ve karar süreci tamamlandı!")
        
        # Display Final outputs at the bottom
        with main_feed:
            st.markdown("---")
            display_research(state)
            display_evidence(state)
            display_judge(state)
            
    except Exception as e:
        st.error(f"❌ Bir hata oluştu: {str(e)}")
        st.exception(e)
    finally:
        st.session_state.is_running = False

