"""
AI Decision Debate System — Interactive CLI Entry Point

Runs the full pipeline:
  User Question → Research Agent → 3-Round Debate (Pro ↔ Contra)
  → Evidence Verifier → Judge Agent → Final Decision Report
"""

import sys
from models import ProAgentOutput, ContraAgentOutput
from router.router import DebateRouter


# ── Display Helpers ──────────────────────────────────────────────
def print_header():
    """Print the system banner."""
    print("\n" + "╔" + "═" * 63 + "╗")
    print("║   🤖 AI DECISION DEBATE SYSTEM                              ║")
    print("║   Çoklu AI Agent Tartışma ve Karar Sistemi                  ║")
    print("╚" + "═" * 63 + "╝")


def print_phase(phase: str):
    """Print a phase transition banner."""
    labels = {
        "research": "📚 ARAŞTIRMA AŞAMASI — Research Agent çalışıyor...",
        "debate": "⚔️  TARTIŞMA AŞAMASI — Pro ve Contra Agent'lar tartışıyor...",
        "evidence": "🔍 KANIT DOĞRULAMA — Evidence Verifier çalışıyor...",
        "judge": "⚖️  KARAR AŞAMASI — Judge Agent analiz yapıyor...",
    }
    print(f"\n{'─' * 65}")
    print(f"  {labels.get(phase, phase)}")
    print(f"{'─' * 65}")


def print_round(round_num: int, pro: ProAgentOutput, contra: ContraAgentOutput):
    """Pretty-print a completed debate round."""
    print(f"\n{'═' * 65}")
    print(f"  TUR {round_num}")
    print(f"{'═' * 65}")

    # ── Pro Agent ────────────────────────────────────────────────
    print(f"\n  🟢 PRO AGENT\n")
    for i, arg in enumerate(pro.arguments, 1):
        print(f"    ✅ Argüman {i}: {arg.title}")
        print(f"       {arg.explanation}")
        if arg.supporting_facts:
            for fact in arg.supporting_facts:
                print(f"         • {fact}")
        print()
    print(f"    📝 {pro.summary}\n")

    # ── Contra Agent ─────────────────────────────────────────────
    print(f"  🔴 CONTRA AGENT\n")
    for i, ca in enumerate(contra.counter_arguments, 1):
        print(f"    ❌ Karşı Argüman {i} → \"{ca.target_argument}\"")
        print(f"       {ca.criticism}")
        if ca.evidence:
            for ev in ca.evidence:
                print(f"         • {ev}")
        print()

    for i, risk in enumerate(contra.risks, 1):
        icon = {"LOW": "🟡", "MEDIUM": "🟠", "HIGH": "🔴"}.get(risk.severity, "⚪")
        print(f"    {icon} Risk [{risk.severity}]: {risk.title}")
        print(f"       {risk.description}")
        print()

    print(f"    📝 {contra.summary}")


def print_research(state):
    """Display Research Agent results."""
    research = state.research
    if not research:
        return

    print(f"\n  📋 Konu Özeti: {research.topic_summary}\n")
    print("  📌 İlgili Bilgiler / Gerçekler:")
    for i, fact in enumerate(research.facts, 1):
        print(f"    {i}. {fact}")


def print_evidence(state):
    """Display Evidence Verifier results."""
    report = state.evidence_report
    if not report:
        return

    print(f"\n{'═' * 65}")
    print("  🔍 KANIT DOĞRULAMA RAPORU")
    print(f"{'═' * 65}\n")

    for i, vc in enumerate(report.verified_claims, 1):
        conf_icon = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(vc.confidence, "⚪")
        print(f"  {i}. İddia: {vc.claim[:100]}{'...' if len(vc.claim) > 100 else ''}")
        print(f"     Kaynak: {vc.evidence_source}")
        print(f"     Güven: {conf_icon} {vc.confidence}")
        print()


def print_judge(state):
    """Display Judge Agent's final decision."""
    decision = state.judge_decision
    if not decision:
        return

    rec_icon = {
        "Destekle": "✅",
        "Reddet": "❌",
        "Belirsiz": "❓",
    }.get(decision.recommendation, "❓")

    print(f"\n{'╔' + '═' * 63 + '╗'}")
    print(f"{'║'}  ⚖️  NİHAİ KARAR RAPORU{' ' * 39}{'║'}")
    print(f"{'╚' + '═' * 63 + '╝'}\n")

    print(f"  📋 Nihai Karar:")
    print(f"     {decision.final_decision}\n")

    print(f"  {rec_icon} Öneri: {decision.recommendation}")
    print(f"  📊 Güven Skoru: {decision.confidence_score}/100\n")

    print("  📝 Gerekçeler:")
    for i, reason in enumerate(decision.reasoning, 1):
        print(f"    {i}. {reason}")

    # ── Argument Scores ──────────────────────────────────────────
    if decision.pro_scores:
        print(f"\n  🟢 Pro Argüman Skorları:")
        for sa in decision.pro_scores:
            s = sa.score
            avg = round((s.logical_consistency + s.evidence_quality + s.argument_strength) / 3, 1)
            print(f"    • {sa.argument_text}")
            print(f"      Mantık: {s.logical_consistency}/10 | Kanıt: {s.evidence_quality}/10 | Güç: {s.argument_strength}/10 | Ort: {avg}")

    if decision.contra_scores:
        print(f"\n  🔴 Contra Argüman Skorları:")
        for sa in decision.contra_scores:
            s = sa.score
            avg = round((s.logical_consistency + s.evidence_quality + s.argument_strength) / 3, 1)
            print(f"    • {sa.argument_text}")
            print(f"      Mantık: {s.logical_consistency}/10 | Kanıt: {s.evidence_quality}/10 | Güç: {s.argument_strength}/10 | Ort: {avg}")


# ── Main ─────────────────────────────────────────────────────────
def main():
    print_header()

    # Initialize the router (full pipeline)
    print("\n  ⏳ Sistem başlatılıyor...")
    router = DebateRouter()
    print("  ✅ Sistem hazır!\n")

    while True:
        print("─" * 65)
        question = input("  💬 Sorunuzu girin (çıkmak için 'q'): ").strip()

        if question.lower() in ("q", "quit", "exit", "çık"):
            print("\n  👋 Sistem kapatılıyor. İyi günler!")
            break

        if not question:
            print("  ⚠️  Lütfen geçerli bir soru girin.")
            continue

        print(f"\n  🔄 Soru analiz ediliyor: \"{question}\"")
        print(f"  🔄 Maksimum tartışma turu: {router.max_rounds}")

        try:
            # Run the full pipeline
            state = router.route(
                question=question,
                on_phase=print_phase,
                on_round=print_round,
            )

            # Display Research results
            print_research(state)

            # Evidence report (already displayed after debate)
            print_evidence(state)

            # Judge decision
            print_judge(state)

            print(f"\n{'═' * 65}")
            print("  ✅ TARTIŞMA TAMAMLANDI")
            print(f"{'═' * 65}\n")

        except KeyboardInterrupt:
            print("\n\n  ⚠️  Tartışma kullanıcı tarafından iptal edildi.")
            continue
        except Exception as e:
            print(f"\n  ❌ Hata oluştu: {e}")
            print("  ℹ️  Ollama sunucusunun çalıştığından emin olun.")
            continue


if __name__ == "__main__":
    main()
