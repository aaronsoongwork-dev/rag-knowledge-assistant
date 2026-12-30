"""Generate the sample knowledge base for the fictional company "Lumenfield Labs".

Writes one file per supported format into sample_docs/:
  employee_handbook.md, it_security_policy.txt, atlas_product_spec.pdf, onboarding_sop.docx

Run:  python scripts/make_sample_docs.py
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "sample_docs"

HANDBOOK_MD = """\
# Lumenfield Labs Employee Handbook

Version 4.2 — effective 1 March 2026. This handbook applies to all full-time and part-time employees
of Lumenfield Labs. Contractors are covered by their own agreements unless a section says otherwise.

## Working hours

The standard work week is 40 hours. Core collaboration hours are 10:00 to 15:00 in your local time
zone; outside core hours you may arrange your schedule with your manager. Overtime for non-exempt
employees must be approved in advance by the manager and is paid at 1.5 times the hourly rate.

## Paid time off

New employees receive 20 days of paid time off (PTO) per calendar year, accrued at 1.67 days per
month starting on the first day of employment. After three years of service the allowance increases
to 25 days per year.

Up to 5 unused PTO days can be carried over into the next calendar year; carried-over days expire on
31 March. Requests of more than three consecutive days must be submitted in the HR portal at least two
weeks in advance. Part-time employees accrue PTO pro rata to their contracted hours.

## Sick leave

Employees receive 10 days of paid sick leave per year, separate from PTO. A doctor's note is required
for absences of more than three consecutive working days. Notify your manager before 10:00 on each day
of absence. Unused sick leave does not carry over.

## Parental leave

Primary caregivers receive 16 weeks of fully paid parental leave; secondary caregivers receive 6 weeks
of fully paid leave. Leave can start up to two weeks before the expected birth or adoption date and
must be taken within 12 months. Employees become eligible after 90 days of employment.

## Remote work

Employees may work remotely up to three days per week with their manager's agreement. Fully remote
arrangements require approval from the department head and HR. Remote employees receive a one-time
home-office stipend of $500 and a monthly internet allowance of $40. Working from another country for
more than 14 days in a year requires prior approval from HR because of tax and immigration rules.

## Expenses and reimbursement

Submit expense claims in the finance portal within 30 days of the purchase. Receipts are required for
every item over $25. The daily meal allowance during business travel is $75. Economy class is required
for flights under six hours; business class may be approved for longer flights by a vice president.
Claims are reimbursed with the next payroll run after approval.

## Code of conduct

Treat colleagues, customers and partners with respect. Harassment and discrimination of any kind are
not tolerated. Report concerns to your manager, to HR, or anonymously through the ethics hotline.
Retaliation against anyone who reports a concern in good faith is prohibited.
"""

SECURITY_TXT = """\
LUMENFIELD LABS - INFORMATION SECURITY POLICY
Policy owner: Chief Information Security Officer. Last reviewed: January 2026.

1. PASSWORDS
Passwords must be at least 14 characters long and must not reuse any of your previous 10 passwords.
Use the company password manager to generate and store passwords. Passwords are not rotated on a fixed
schedule; change a password immediately if you suspect it has been exposed. Never share passwords,
including with IT staff - IT will never ask for your password.

2. MULTI-FACTOR AUTHENTICATION
Multi-factor authentication (MFA) is mandatory for email, single sign-on, VPN, source code hosting and
every system that holds customer data. Administrators of production systems must use a hardware
security key; SMS codes are not accepted as a second factor for administrators.

3. DEVICES
Company laptops must have full-disk encryption enabled and lock automatically after 5 minutes of
inactivity. Operating system security updates must be installed within 7 days of release. USB mass
storage devices are blocked on company laptops; use the approved cloud storage to share files.
Lost or stolen devices must be reported to the IT service desk within 1 hour.

4. NETWORK ACCESS
The company VPN is required when working from public Wi-Fi networks such as hotels, cafes and
airports. Personal devices may access email and chat through the managed mobile app only; they must not
be used to access production systems.

5. DATA CLASSIFICATION
All information is classified as Public, Internal, Confidential or Restricted. Customer personal data
and credentials are Restricted: they may only be stored in approved systems, must be encrypted at rest
and in transit, and must never be pasted into external AI tools or personal email. Confidential
documents may be shared externally only under a signed non-disclosure agreement.

6. INCIDENT REPORTING
Report suspected security incidents, including phishing emails, malware or accidental data disclosure,
to the security team within 1 hour through the #security-incidents channel or the "Report phishing"
button in the mail client. Do not try to investigate or clean up an incident yourself.

7. ACCESS REVIEWS
Managers review their team's system access every quarter. Access is removed within 24 hours when an
employee leaves the company or changes roles.
"""

PDF_PAGES = [
    """Atlas Platform - Product Specification
Document version 3.1, Lumenfield Labs Product Management, February 2026.

1. Overview
Atlas is Lumenfield Labs' data integration platform. It ingests events from customer applications,
transforms them with configurable pipelines, and delivers them to analytics warehouses. Atlas is sold
in three plans: Starter, Business and Enterprise.

2. Plans
Starter includes up to 5 pipelines and 10 million events per month. Business includes up to 50
pipelines and 250 million events per month. Enterprise has unlimited pipelines, custom event volumes,
single sign-on and a dedicated customer success manager.""",
    """3. REST API and rate limits
The Atlas REST API is available at a regional base URL and uses OAuth 2.0 client credentials.
Requests are limited to 1,000 requests per minute per workspace on the Starter and Business plans and
5,000 requests per minute on the Enterprise plan. Requests over the limit receive HTTP status 429 with a
Retry-After header that states how many seconds to wait before retrying.

The maximum request payload is 5 MB. Batch ingestion endpoints accept up to 500 events per request.
API keys created before version 3.0 are deprecated and stop working on 30 June 2026.""",
    """4. Service level agreement
Atlas guarantees 99.95% monthly uptime for Business and Enterprise plans and 99.5% for Starter. If
monthly uptime falls below the guarantee, customers receive service credits of 10% of the monthly fee
for each 0.1 percentage point below target, up to 50%.

5. Support
Priority 1 incidents (production down) receive a first response within 15 minutes, 24 hours a day, for
Enterprise customers, and within 1 hour for Business customers. Starter customers are supported by
email during business hours with a first response within one business day.""",
    """6. Data retention and residency
Pipeline logs are retained for 90 days. Raw events are kept for 7 days to allow replay, and backups are
retained for 35 days. Customers can choose data residency in the EU (Frankfurt) or the US (Virginia)
when creating a workspace; the region cannot be changed later.

7. Security
All data is encrypted at rest with AES-256 and in transit with TLS 1.2 or higher. Atlas is audited
annually against SOC 2 Type II.""",
]


def write_markdown() -> None:
    (OUT / "employee_handbook.md").write_text(HANDBOOK_MD, encoding="utf-8")


def write_text() -> None:
    (OUT / "it_security_policy.txt").write_text(SECURITY_TXT, encoding="utf-8")


def write_pdf() -> None:
    import pymupdf

    doc = pymupdf.open()
    for page_number, text in enumerate(PDF_PAGES, start=1):
        page = doc.new_page(width=595, height=842)  # A4
        rect = pymupdf.Rect(56, 56, 539, 780)
        overflow = page.insert_textbox(rect, text, fontsize=10.5, fontname="helv", lineheight=1.35)
        if overflow < 0:
            raise RuntimeError(f"PDF page {page_number} text does not fit")
        page.insert_text((56, 812), f"Atlas Product Specification - page {page_number}", fontsize=8, fontname="helv")
    doc.save(str(OUT / "atlas_product_spec.pdf"))
    doc.close()


def write_docx() -> None:
    import docx

    d = docx.Document()
    d.add_heading("New Employee Onboarding SOP", level=0)
    d.add_paragraph("Standard operating procedure owned by People Operations. Applies to every new hire at Lumenfield Labs.")

    d.add_heading("Before day one", level=1)
    d.add_paragraph("The hiring manager submits the new-hire request in the HR portal at least 10 business days before the start date.")
    d.add_paragraph("IT prepares and ships the laptop so that it arrives at least 5 business days before the start date.")
    d.add_paragraph("The manager assigns an onboarding buddy from the same team and shares the first-week schedule with the new hire.")

    d.add_heading("Day one checklist", level=1)
    for step in [
        "Collect your laptop and security key, or confirm the delivery for remote hires.",
        "Sign in to single sign-on and set up multi-factor authentication with the IT service desk.",
        "Complete the security awareness training (45 minutes) before accessing customer data.",
        "Meet your manager and your onboarding buddy.",
        "Review and sign the employee handbook acknowledgement in the HR portal.",
    ]:
        d.add_paragraph(step, style="List Number")

    d.add_heading("Systems access", level=1)
    d.add_paragraph("Access beyond the default tools is requested through the IT service desk. Approval times:")
    table = d.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    for cell, title in zip(table.rows[0].cells, ["System", "Owner", "Request via", "Approval time"]):
        cell.text = title
    for row in [
        ("Email and chat", "IT", "Automatic", "Day one"),
        ("Source code hosting", "Engineering", "IT service desk", "1 business day"),
        ("Production systems", "Platform team", "Access request + manager approval", "3 business days"),
        ("Finance portal", "Finance", "Manager request", "2 business days"),
    ]:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

    d.add_heading("30-60-90 day plan", level=1)
    d.add_paragraph("By day 30 the new hire completes all mandatory training and ships a first small contribution. "
                    "By day 60 they own a recurring responsibility. By day 90 the manager holds a formal check-in "
                    "and confirms the end of the probation period.")

    d.add_heading("Onboarding buddy program", level=1)
    d.add_paragraph("The buddy meets the new hire at least twice a week during the first month and answers practical "
                    "questions about tools and team norms. Buddies receive a $100 team-lunch budget for the first month.")
    d.save(str(OUT / "onboarding_sop.docx"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_markdown()
    write_text()
    write_pdf()
    write_docx()
    print(f"Sample documents written to {OUT}")


if __name__ == "__main__":
    main()
