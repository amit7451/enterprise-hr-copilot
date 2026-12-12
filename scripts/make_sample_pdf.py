"""Regenerates data/sample_docs/leave_policy.pdf (3 pages).

Only needed if you edit the sample text. Requires:  pip install reportlab
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "leave_policy.pdf"
styles = getSampleStyleSheet()
H, B = styles["Heading2"], styles["BodyText"]

PAGE_1 = [
    ("Acme Tech Pvt Ltd - Leave Policy", styles["Title"]),
    ("SAMPLE DOCUMENT FOR DEMONSTRATION ONLY. Acme Tech Pvt Ltd is a fictional company. Version 3.1, "
     "effective 1 January 2026.", B),
    ("1. Purpose and scope", H),
    ("This policy explains the leave that employees of Acme Tech Pvt Ltd are entitled to, how to apply for it "
     "and how it is approved. It applies to all permanent full-time employees from their first day of service.", B),
    ("2. Annual leave entitlements", H),
    ("Each employee receives the following leave per calendar year: Annual leave - 18 working days, credited "
     "at 1.5 days per month; Sick leave - 12 working days; Casual leave - 6 working days.", B),
    ("3. How leave days are counted", H),
    ("Leave is counted in working days (Monday to Friday). Weekends and declared company holidays that fall "
     "inside a leave period are not deducted from the leave balance. Half-day leave is deducted as 0.5 day.", B),
]
PAGE_2 = [
    ("4. Applying for leave and notice periods", H),
    ("Annual leave of up to 3 working days must be requested at least 7 calendar days in advance. Annual leave "
     "of 4 or more consecutive working days must be requested at least 14 calendar days in advance. Casual "
     "leave needs at least 1 day of notice and cannot exceed 3 consecutive working days.", B),
    ("Sick leave: the employee must inform their manager before the start of the working day. A medical "
     "certificate is required if sick leave lasts more than 2 consecutive working days.", B),
    ("5. Approval", H),
    ("Leave requests are reviewed by the line manager and HR. A decision is normally given within 3 working "
     "days. Leave is not confirmed until the request status shows Approved. An employee may cancel an approved "
     "request any time before the leave start date.", B),
    ("6. Carry forward and encashment", H),
    ("Up to 5 unused Annual leave days may be carried forward to the next calendar year. Carried-forward days "
     "expire on 31 March of the new year. Sick leave and Casual leave cannot be carried forward. Unused leave "
     "cannot be encashed during employment.", B),
]
PAGE_3 = [
    ("7. Parental leave", H),
    ("Maternity leave: 26 weeks of paid leave for the first two children, as per applicable law. Paternity "
     "leave: 5 working days of paid leave, to be taken within 3 months of the child's birth.", B),
    ("8. Other leave", H),
    ("Bereavement leave: 3 working days on the death of an immediate family member. Marriage leave: 5 working "
     "days, once during employment. These are in addition to the leave in section 2.", B),
    ("9. Unpaid leave", H),
    ("Unpaid leave (loss of pay) needs prior written approval from HR and cannot exceed 30 days in a calendar "
     "year. It may only be requested after the relevant paid leave balance has been used.", B),
]

story = []
for i, page in enumerate((PAGE_1, PAGE_2, PAGE_3)):
    for text, style in page:
        story += [Paragraph(text, style), Spacer(1, 8)]
    if i < 2:
        story.append(PageBreak())

OUT.parent.mkdir(parents=True, exist_ok=True)
SimpleDocTemplate(str(OUT), pagesize=A4, title="Leave Policy (Sample)").build(story)
print("wrote", OUT)
