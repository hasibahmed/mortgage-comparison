from datetime import datetime
from mortgage_model import Deal, generate_report_pdf, generate_report_html

# --- Inputs ---
PRINCIPAL   = 144_000
EXIT_YEARS  = 5          # normalize comparisons across deals
MONTHLY_CAP = 1_200      # optional monthly cap

deals = [
    Deal(name="LB 5y 4.28%", rate=4.28, fixed_years=5, monthly_payment=788, erc_rate=0.0).to_dict(),
    Deal(name="BRC 5y 4.34%", rate=4.34, fixed_years=5, monthly_payment=792, erc_rate=0.0).to_dict(),
    Deal(name="SBS 5y 4.34%", rate=4.34, fixed_years=5, monthly_payment=793, erc_rate=0.0).to_dict(),
    Deal(name="HAL 5y 4.38%", rate=4.38, fixed_years=5, monthly_payment=796, erc_rate=0.0).to_dict(),
    Deal(name="BI 7y 4.75%", rate=4.75, fixed_years=7, monthly_payment=821, erc_rate=2.0).to_dict(),
    Deal(name="NW 10y 4.99%", rate=4.99, fixed_years=10, monthly_payment=847, erc_rate=5.0).to_dict(),
    Deal(name="NW 10y 5.09%", rate=5.09, fixed_years=10, monthly_payment=849, erc_rate=5).to_dict(),
    Deal(name="VM 10y 5.29%", rate=5.29, fixed_years=10, monthly_payment=866, erc_rate=5.0).to_dict(),
]

# --- Timestamped filenames ---
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
pdf_path  = f"{ts}_report.pdf"
html_path = f"{ts}_report.html"

# --- Generate PDF (landscape table + all comparison charts) ---
# ranked = generate_report_pdf(
#     deals=deals,
#     principal=PRINCIPAL,
#     monthly_cap=MONTHLY_CAP,
#     exit_years=EXIT_YEARS,
#     output_path=pdf_path,
# )
# print(f"Saved:\n  PDF : {pdf_path}")

# --- Generate minimal HTML with the same content (embedded images) ---
_ = generate_report_html(
    deals=deals,
    principal=PRINCIPAL,
    monthly_cap=MONTHLY_CAP,
    exit_years=EXIT_YEARS,
    output_path=html_path,
)

print(f"Saved:\n  HTML: {html_path}")