"""Generate realistic multi-page Enterprise SaaS Operations PDFs for RAG testing.

Why generate our own structured enterprise PDFs?
1. Deterministic, reproducible ground truth for RAGAS offline & regression evaluations.
2. Intentionally includes dense semantic prose, structured tables, exact error/form codes
   (to prove BM25 + Dense hybrid search beats pure vector search), and multi-page sections
   (to verify page-level inline citations like [acme_cloud_sla_policy.pdf, p. 2]).
3. Cross-references the relational SQL database seeded by `scripts/seed_db.py` so our
   multi-agent router can answer hybrid Docs + SQL questions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fpdf import FPDF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DOCS_DIR = PROJECT_ROOT / "data" / "raw_docs"


class EnterpriseDocPDF(FPDF):
    def __init__(self, doc_title: str, doc_code: str, department: str) -> None:
        super().__init__()
        self.doc_title = doc_title
        self.doc_code = doc_code
        self.department = department
        self.set_auto_page_break(auto=True, margin=18)

    def header(self) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(100, 100, 100)
        self.cell(
            0,
            6,
            f"ACME CLOUD ENTERPRISE | {self.doc_code} | Dept: {self.department}",
            new_x="LMARGIN",
            new_y="NEXT",
            align="L",
        )
        self.set_draw_color(200, 200, 200)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"{self.doc_title} - Page {self.page_no()}/{{nb}}", align="C")

    def add_title_block(self, subtitle: str, effective_date: str, version: str) -> None:
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(20, 40, 80)
        self.multi_cell(self.epw, 9, self.doc_title, new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 10)
        self.set_text_color(60, 60, 60)
        self.multi_cell(
            self.epw,
            6,
            f"{subtitle}\nEffective Date: {effective_date} | Version: {version}",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.ln(5)

    def add_section(self, heading: str, paragraphs: list[str]) -> None:
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(20, 40, 80)
        self.multi_cell(self.epw, 7, heading, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        for p in paragraphs:
            self.multi_cell(self.epw, 5.5, p, new_x="LMARGIN", new_y="NEXT")
            self.ln(2.5)
        self.ln(2)

    def add_simple_table(self, headers: list[str], rows: list[list[str]], col_widths: list[int]) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(230, 238, 250)
        self.set_text_color(20, 40, 80)
        for header, width in zip(headers, col_widths, strict=True):
            self.cell(width, 7, header, border=1, fill=True)
        self.ln()
        self.set_font("Helvetica", "", 9)
        self.set_text_color(30, 30, 30)
        for row in rows:
            for val, width in zip(row, col_widths, strict=True):
                self.cell(width, 6.5, val, border=1)
            self.ln()
        self.ln(4)


def build_sla_policy_pdf(output_path: Path) -> dict[str, Any]:
    pdf = EnterpriseDocPDF(
        doc_title="Acme Cloud Enterprise Service Level Agreement (SLA) Policy",
        doc_code="POL-SLA-2026",
        department="Operations",
    )
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.add_title_block(
        subtitle="Official Uptime Commitments, Incident Response Targets, and Service Credit Rules",
        effective_date="2026-01-01",
        version="3.2",
    )

    pdf.add_section(
        "Section 1. Purpose and Scope",
        [
            "This Service Level Agreement (SLA) Policy governs availability, support response times, and "
            "remediation credits for all commercial customers subscribing to Acme Cloud Enterprise SaaS "
            "services. Tiers are strictly limited to Enterprise Platinum, Business Gold, and Standard Silver. "
            "Acme Cloud does not offer a Diamond or Titanium tier.",
            "All response times are measured from the UTC timestamp when a verified Priority 1 (P1) or "
            "Priority 2 (P2) ticket is opened in the Acme Support Portal until an accredited engineer posts "
            "the first substantive diagnostic response.",
        ],
    )

    pdf.add_section(
        "Section 2. Service Tiers, Uptime Targets, and P1 Response Commitments",
        [
            "The table below specifies the binding contractual thresholds for each active subscription tier:",
        ],
    )
    pdf.add_simple_table(
        headers=["Tier", "Monthly Uptime", "P1 Response SLA", "P2 Response SLA", "Breach Credit"],
        rows=[
            ["Platinum", "99.99%", "15 minutes", "1 hour", "25% of MRR"],
            ["Gold", "99.90%", "60 minutes", "4 hours", "15% of MRR"],
            ["Silver", "99.50%", "4 hours (240 min)", "12 hours", "10% of MRR"],
        ],
        col_widths=[28, 34, 40, 36, 40],
    )

    # Page 2: Credit calculation & Exclusions
    pdf.add_page()
    pdf.add_section(
        "Section 3. Service Credit Calculation Rules",
        [
            "3.1 Single Breach Credit: When Acme Cloud misses the P1 Response SLA or Monthly Uptime target "
            "for a qualifying incident, the customer is eligible for a single-incident Service Credit equal "
            "to the Breach Credit percentage in Section 2 multiplied by the customer's Monthly Recurring "
            "Revenue (MRR) for the affected billing month.",
            "3.2 Monthly Cap: Total Service Credits issued in any calendar month shall never exceed 30% of "
            "the customer's MRR for that month, even if multiple SLA breaches occur within the same cycle.",
            "3.3 Filing Window: Customers must request an SLA credit within 30 calendar days of the "
            "incident resolution date. Requests filed after 30 days are automatically ineligible.",
        ],
    )

    pdf.add_section(
        "Section 4. Mandatory SLA Exclusions (Non-Qualifying Events)",
        [
            "Service Credits do NOT apply to downtime or delayed responses resulting from any of the "
            "following excluded conditions:",
            "Section 4.1 Scheduled Maintenance: Planned maintenance windows announced at least 72 hours "
            "in advance and tagged in incident telemetry with error code ERR-SLA-MAINT are strictly excluded "
            "from SLA breach calculations and yield 0% credit.",
            "Section 4.2 Customer-Induced Misconfiguration: Outages triggered by invalid customer IAM "
            "policies, expired customer TLS certificates, or customer API traffic exceeding contracted burst "
            "quotas (error code ERR-RATE-429) are excluded from Service Credits.",
            "Section 4.3 Force Majeure and Upstream Cloud Failures: Regional natural disasters or third-party "
            "internet backbone outages outside Acme Cloud's operational control are excluded.",
        ],
    )

    pdf.output(str(output_path))
    return {
        "filename": output_path.name,
        "doc_id": "POL-SLA-2026",
        "title": "Acme Cloud Enterprise SLA Policy",
        "department": "operations",
        "doc_type": "policy",
        "effective_year": 2026,
        "version": "3.2",
    }


def build_billing_sop_pdf(output_path: Path) -> dict[str, Any]:
    pdf = EnterpriseDocPDF(
        doc_title="Refund, Service Credit, and Billing Adjustments SOP",
        doc_code="SOP-FIN-2026",
        department="Finance & Billing",
    )
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.add_title_block(
        subtitle="Standard Operating Procedure for Issuing SLA Credits, Refunds, and Approval Routing",
        effective_date="2026-02-01",
        version="2.4",
    )

    pdf.add_section(
        "Section 1. Credit Approval Authority Matrix",
        [
            "Every SLA service credit or invoice refund must pass approval routing based on the total USD "
            "credit value before being posted to the customer's billing ledger.",
        ],
    )
    pdf.add_simple_table(
        headers=["Credit Amount (USD)", "Required Approver", "Required Form", "Target Turnaround"],
        rows=[
            ["Up to $500", "Support Team Lead", "FIN-101 (Auto-Log)", "2 business days"],
            ["$500.01 to $5,000", "VP of Finance", "FIN-204 (Credit Memo)", "5 business days"],
            ["Over $5,000", "CFO + General Counsel", "FIN-309 (Exec Waiver)", "10 business days"],
        ],
        col_widths=[42, 48, 52, 40],
    )

    pdf.add_section(
        "Section 2. Form FIN-204 Submission Requirements",
        [
            "When a service credit exceeds $500.00 and is at most $5,000.00, the Account Manager must submit "
            "Form FIN-204 (Enterprise Credit Memo) to the VP of Finance. Form FIN-204 must attach: "
            "(a) the verified Support Ticket ID, (b) the root-cause error code confirming no Section 4 SLA "
            "exclusion applies, and (c) the customer's active MRR from the billing database.",
            "Approved credits are applied strictly as a line-item deduction on the customer's next monthly "
            "invoice. Direct cash refunds to a bank account or credit card are prohibited for SLA breaches "
            "and are only permitted for duplicate billing charges (error code ERR-BILL-DUP).",
        ],
    )

    pdf.add_page()
    pdf.add_section(
        "Section 3. Enterprise Order Disputes and Overdue Invoices",
        [
            "3.1 Grace Period: Enterprise invoices have Net-30 payment terms. Accounts overdue by more than "
            "45 days enter Soft Hold (billing_status = 'past_due'), during which non-critical feature upgrades "
            "are paused, though P1 production support remains active.",
            "3.2 Credit Eligibility While Past Due: Accounts with overdue balances exceeding 60 days cannot "
            "receive discretionary goodwill credits, though contractually mandated SLA credits may be offset "
            "directly against the delinquent balance.",
        ],
    )

    pdf.output(str(output_path))
    return {
        "filename": output_path.name,
        "doc_id": "SOP-FIN-2026",
        "title": "Refund and Billing Adjustments SOP",
        "department": "billing",
        "doc_type": "sop",
        "effective_year": 2026,
        "version": "2.4",
    }


def build_incident_runbook_pdf(output_path: Path) -> dict[str, Any]:
    pdf = EnterpriseDocPDF(
        doc_title="Production Incident Escalation & Error Code Runbook",
        doc_code="RUN-ENG-2026",
        department="Engineering SRE",
    )
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.add_title_block(
        subtitle="Severity Definitions, PagerDuty Escalation Paths, and Root-Cause Error Codes",
        effective_date="2026-01-15",
        version="4.1",
    )

    pdf.add_section(
        "Section 1. Incident Severity Classification",
        [
            "P1 (Critical Outage): Complete production service unavailability, data loss risk, or authentication "
            "failure affecting >10% of requests for an Enterprise account. Requires immediate paging of the "
            "Primary SRE On-Call and Incident Commander (IC) within 5 minutes.",
            "P2 (Degraded Performance): Partial service degradation, elevated p99 latency (>3000ms), or failure "
            "of a non-critical subsystem where a workaround exists.",
            "P3 (Minor Issue): Cosmetic defects, documentation errors, or single-user configuration inquiries.",
        ],
    )

    pdf.add_section(
        "Section 2. Standard Platform Error Codes & Remediation",
        [
            "ERR-DB-POOL-EXHAUSTED: Indicates primary PostgreSQL connection pool saturation (PgBouncer active "
            "connections > 95%). Classified as an Acme Cloud infrastructure fault (SLA-qualifying). Immediate "
            "action: scale read replicas, terminate idle-in-transaction sessions > 60s, and escalate to Core DB SRE.",
            "ERR-AUTH-503: Upstream OIDC / SSO identity broker timeout during token validation. Classified as "
            "an Acme Cloud fault unless caused by customer IdP downtime. Failover to secondary regional auth cluster.",
            "ERR-RATE-429: Customer exceeded contractual API requests-per-second quota. Not an Acme Cloud fault "
            "(excluded from SLA credits per POL-SLA-2026 Section 4.2). Advise customer to implement exponential backoff.",
            "ERR-SLA-MAINT: Planned maintenance window banner active with >72h advance notice. Excluded from SLA "
            "credits per POL-SLA-2026 Section 4.1.",
        ],
    )

    pdf.add_page()
    pdf.add_section(
        "Section 3. Escalation Matrix and Post-Mortem Policy",
        [
            "If a P1 incident remains unacknowledged for 10 minutes, PagerDuty automatically escalates from "
            "Primary SRE to Secondary SRE and the Engineering Manager on call. If duration exceeds 60 minutes, "
            "the VP of Engineering and Customer Success Director must be paged.",
            "All P1 incidents require a blameless Root Cause Analysis (RCA) report delivered to affected "
            "Platinum and Gold customers within 5 business days of incident closure.",
        ],
    )

    pdf.output(str(output_path))
    return {
        "filename": output_path.name,
        "doc_id": "RUN-ENG-2026",
        "title": "Production Incident Escalation Runbook",
        "department": "engineering",
        "doc_type": "runbook",
        "effective_year": 2026,
        "version": "4.1",
    }


def generate_all() -> list[dict[str, Any]]:
    RAW_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = [
        build_sla_policy_pdf(RAW_DOCS_DIR / "acme_cloud_sla_policy.pdf"),
        build_billing_sop_pdf(RAW_DOCS_DIR / "refund_and_billing_sop.pdf"),
        build_incident_runbook_pdf(RAW_DOCS_DIR / "incident_escalation_runbook.pdf"),
    ]
    manifest_path = RAW_DOCS_DIR / "metadata_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    docs = generate_all()
    print(f"Generated {len(docs)} enterprise PDFs in {RAW_DOCS_DIR}:")
    for doc in docs:
        print(f"  - {doc['filename']} ({doc['doc_id']}, dept={doc['department']})")
